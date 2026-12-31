# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Route prefill steps' attention over BF16 storage, or a global layer's q4_gs32_zpf16 or NVFP4 storage, to Helion's BF16-KV attention plan.

``docs/source/backends/cuda/cuda-overview.md`` describes the modes, what the
swap serves and how it reports its choices. In short:

- The swap is a prefill-attention emitter of ``LowerOffGraphKVPass``
  (``HelionPrefillAttention``): the batched-sequence decomposition calls it
  where it would emit ``sdpa_varlen``, with the call's facts as plain values
  (``PrefillAttention``) and its query, K and V storage views and the off-graph
  KV cache's ``seq_info``, while the decomposition is traced.
- ``OFF`` (the default) builds no emitter. ``ON`` emits, for each dynamic
  prefill step's call that the plan computes as ``sdpa_varlen`` does
  (``eligibility``), a ``torch.cond`` on the step length T: the plan's
  runtime-length launch from its layer kind's ``min_query`` rows up
  (``ROUTES``, the export-time routing policy), ``sdpa_varlen`` below; any other
  call is ``sdpa_varlen``. A static step's call is left: the static steps of the
  programs the swap serves are decode widths (``forward_{N}`` up to 64 rows,
  DFlash's verify blocks).
- The Helion branch calls the tensor-only form of ExecuTorch's copy of the
  plan's source (``kernels/bf16_kv_attention.py``, ``plan_source``) on a
  contiguous copy of the query, the K and V storage views and ``seq_info``,
  which ``LowerHelionPass`` compiles. ``FinishHelionPrefillAttentionPass``
  names each call's aligned operands (``ALIGNED_OPERANDS_META``) and ranges of T
  (``M_RANGES_META``; each range's knobs are in ``T_RANGE_CONFIGS``) and
  reports, per layer, what the emitter chose.
- The call reads the off-graph KV cache's own ``seq_info``. In a program
  lowered for ``max_seqs`` 1 the kernel is the source's one-segment spelling,
  which reads the first row's ``q_len``, ``col`` and ``kv_end``
  (``seq_info.py``) and no ``q_start``: the runtime writes a one-sequence
  step's run of query rows, from row 0, in the first row
  (``runtime/cuda_kv_cache.cpp``). In a program of several sequences it is
  the plan's layout-agnostic (varlen) spelling, which serves every row of the
  table in one launch: it reads ``q_start``, ``q_len``, ``kv_end`` and ``col``
  as strided views of ``seq_info``'s columns and the storage as flat rows, a
  key at row ``col + slot * stride``, the row stride the cache's physical
  columns (the columns field of the first row), which the runtime grows and
  compacts under the declared ones (``_varlen_arguments``). A global
  layer's NVFP4 storage there runs on the plan's NVFP4 mode
  (``kernels/nvfp4_kv_attention.py``), which reads the packed storage itself,
  with no BF16 scratch, when Helion has it (``missing_nvfp4_plan``); a global
  layer's q4_gs32_zpf16 storage keeps ``sdpa_varlen`` there
  (``triton::kv_scratch`` decodes one sequence's history). A global layer's
  BF16 call there also keeps ``sdpa_varlen`` for the step's segments of fewer
  than its route's ``short_segment_rows`` rows (decode rows batched with a
  prompt): the Helion call reads a ``q_len`` without
  them and an ``sdpa_varlen`` call a copy of ``seq_info`` with only them, and the two outputs,
  each zero on the rows it does not cover, are added. The plan sweeps a
  segment's history in one CTA per kv head and group of 4 rows, so a decode
  row with a long history would set the step's time; ``sdpa_varlen``'s decode
  kernel splits it. A sliding layer's segments see at most its window.

In a program of one sequence, a global layer's q4_gs32_zpf16 or NVFP4 storage
(``nvfp4_kv.py``: E2M1 codes, then one E4M3 scale per 16 values, a unit global
scale) is served as ``sdpa_varlen`` serves it: ``triton::kv_scratch`` decodes
the step's history
into a ``[R, 1, H_kv, D]`` BF16 scratch with a copy of ``seq_info`` naming its
one column, and the Helion call runs over them, inside the torch.cond's Helion
branch only. R is the storage's backed rows, so every history the storage holds
runs on the plan: the rows of ``sdpa_varlen``'s own BF16 scratch
(``_SCRATCH_BYTES``; 131072 at 2 kv heads of 128) or fewer, or a pool whose
BF16 K and V take at most ``SCRATCH_MAX_BYTES`` (2 GiB): a pool declared for a
1M-token ``max_seq_len`` at 2 kv heads of 128 takes a 1 GiB scratch. A larger
pool (past 2M tokens at 2 kv heads) keeps ``sdpa_varlen``, decided at export
and left by design (``eligibility``), so the program never allocates a scratch
past the threshold. The report logs each choice at INFO level. The export's
capture of a call over a whole-pool scratch allocates that scratch on the GPU.

Rows of the scratch past the history are never written, and the plan never
reads them: its K and V loads zero-fill the keys past ``kv_end`` (``issue`` in
Helion's ``bf16_kv_attention_runtime.py``, ``sm120_bf16_kv_attention_runtime.py``
before the plan's rename).

The emitter keeps every call on ``sdpa_varlen``, with an INFO line, unless the
export GPU is in ``_PLAN_DEVICES`` and the target is not
Windows, and with a warning when Helion lacks what the swaps need
(``missing_helion_plan``). The report names the calls it keeps for a reason
other than the plan's design; the strict mode (``strict_mode``) raises
instead of logging, in both cases (a method with no attention call passes).
"""

from __future__ import annotations

import atexit
import hashlib
import importlib
import importlib.util
import logging
import operator
import os
import re
import shutil
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Callable, cast, NamedTuple

import sympy
import torch
import torch._inductor.inductor_prims  # noqa: F401 (registers prims.inductor_force_stride_order)
from executorch.backends.cuda.passes import helion_cute
from executorch.backends.cuda.passes.lower_helion import (
    ALIGNED_OPERANDS_META,
    DISJOINT_OPERANDS_META,
    DYNAMIC_MIN_SIZE,
    HELION_HOP_NAMES,
    keep_triton_side_tables,
    M_RANGES_META,
    require_cute_export,
)

from executorch.backends.cuda.passes.lower_offgraph_kv import (
    batched_sequence_max_segments,
    kv_format_id,
    OFFGRAPH_KV_COMPILE_SPEC,
    PrefillAttention,
    sdpa_varlen_attention,
)
from executorch.backends.cuda.triton.kernels.quant_kv import (
    KV_FORMAT_BF16,
    KV_FORMAT_NVFP4,
    KV_FORMAT_Q4_GS32_ZPF16,
    kv_format_spec,
)
from executorch.backends.cuda.triton.kernels.sdpa_varlen import (
    _check_runtime_pitch_kv,
    DECODE_MAX_QUERY,
    max_scratch_rows as _sdpa_varlen_scratch_rows,
)
from executorch.backends.cuda.triton.kernels.seq_info import (
    SEQ_INFO_COL,
    SEQ_INFO_COLUMNS,
    SEQ_INFO_FIELDS,
    SEQ_INFO_KV_END,
    SEQ_INFO_Q_LEN,
    SEQ_INFO_Q_START,
    SEQ_INFO_WIDTH,
)
from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx import GraphModule, Node
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing

logger: logging.Logger = logging.getLogger(__name__)

COMPILE_SPEC_KEY = "helion_attention_mode"
MODES = ("OFF", "ON")
# ON (or 1): a call the emitter keeps on sdpa_varlen for any reason but the
# plan's design raises instead of logging (FinishHelionPrefillAttentionPass),
# and so does a call the export GPU, the target or Helion leaves unable to run
# the plan. A method with no attention call (a vision encoder, embeddings)
# passes.
STRICT_COMPILE_SPEC_KEY = "helion_attention_strict"
STRICT_ENVIRONMENT_VARIABLE = "EXECUTORCH_CUDA_HELION_ATTENTION_STRICT"
# A global layer's q4_gs32_zpf16 scratch holds its whole pool when the pool
# fits sdpa_varlen's own scratch rows, or when the pool's BF16 K + V take at
# most this many bytes; a larger pool's call keeps sdpa_varlen
# (_whole_pool_refusal).
SCRATCH_MAX_BYTES = 2 << 30

# The tensor-only kernel source modules by name, and the directory this
# process writes their files to (removed at exit), under _SOURCE_LOCK.
_SOURCE_LOCK = threading.Lock()
_SOURCE_MODULES: dict[str, Any] = {}
_SOURCE_DIRECTORY: Path | None = None
_GROUPS = 16
_HEAD_DIM = 128
# The one config LowerHelionPass needs, under the plan's own knobs (each
# range's in T_RANGE_CONFIGS); the block sizes are the displaced lowering's,
# which the plan does not read.
_CONFIG = {"block_sizes": [64, 8]}


class Route(NamedTuple):
    """Which of a layer kind's dynamic prefill calls the plan serves: steps of
    at least ``min_query`` rows (a shorter step takes the torch.cond's
    sdpa_varlen branch) and, in a program of several sequences, the step's
    segments of at least ``short_segment_rows`` rows (the shorter ones keep
    sdpa_varlen beside the Helion call, ``HelionPrefillAttention._emit``; 0:
    every segment on the plan)."""

    min_query: int
    short_segment_rows: int


# The export-time routing policy, per layer kind: "sliding", "global" (BF16
# storage, or a program of one sequence's q4_gs32_zpf16 or NVFP4 storage over
# its BF16 scratch) and "global_nvfp4" (a global layer's NVFP4 storage on the
# plan's NVFP4 mode). From a sweep on an RTX 5080 of sdpa_varlen against the plan at
# T_RANGE_CONFIGS (CUDA-graph replays; 1 and 16 sequences; histories 0, 8k and
# 32k; with and without 15 decode rows at 2k and 32k; T on a 32-row grid): the
# plan wins a sliding layer's steps from 160-192 rows and a BF16 global layer's
# from 256; the split wins where a step's decode rows see long histories (decode rows at
# 100k: 2.18 ms on the plan alone, 1.06 ms split). "global_nvfp4", from the same
# sweep at 16 sequences (T 64 .. 4096): the plan wins from 256 rows (geomean
# 1.14x over the nine history/decode mixes at 256, 1.15x at 512, 1.13x at 1024,
# 1.16x at 4096; 0.89-0.95x below 256), and the split loses more than it wins
# (geomean over T >= 256 below the plan alone at 5 of 7 T), so it has none.
# SM100 and SM103 take these thresholds untuned: no sweep ran on them.
# Not validated either: the RTX 5090
# (twice the SMs, other wave steps), steps of several prompts, DFlash's verify
# blocks, decode rows past 32k in the sweep, and end-to-end throughput.
ROUTES: dict[str, Route] = {
    "sliding": Route(min_query=192, short_segment_rows=0),
    "global": Route(min_query=256, short_segment_rows=17),
    "global_nvfp4": Route(min_query=256, short_segment_rows=0),
}


# The routes on an SM89 export GPU (RTX 4090), against what the program runs in
# the plan's place there: sdpa_varlen at the tile its compile times (the 32-key
# tile wherever it has two candidates, a q4_gs32_zpf16 layer's BF16 scratch
# among them) or at its one 64-key tile. From CUDA-graph replays on an RTX 4090,
# one sequence: a global layer's q4_gs32_zpf16 storage at histories of 4k, 32k
# and 128k (kv_scratch then the plan, against sdpa_varlen's own scratch), a
# sliding layer's 2048-key BF16 ring at 8k and 32k, T on a grid of 8 to 32 rows
# from 192 to 1280 and at 1536 and 2048. Both kernels step with T (sdpa_varlen
# with each 64-row query tile, the plan at other T), so the plan's lead is a
# staircase: a sliding layer's steps win from 257 rows (1.00-1.49x against the
# 32-key tile, 1.01-1.44x against the 64-key one; 0.83-1.00x at 192-256), a
# global layer's from 513 (1.00-1.52x; the plan loses at 192-256, 352-384 and
# 512 rows, by up to 28%, and wins at 264-320 and 416-480, which the one
# threshold gives up). A prompt's first step, whose history is the step itself,
# is cheaper on both (15-900 us a layer up to 4096 rows), and there the plan
# also loses some lengths past these thresholds (a sliding layer's 352-704 rows
# by up to 28%, a global layer's 896-1536 by up to 20%): at most 0.3 ms of a
# step that takes 50-600 ms, while a longer prompt's last step of the same
# length, over its history, is 1.0-1.5x faster on the plan. The plan's NVFP4
# mode does not run there (_PACKED_DEVICES).
ROUTES_SM89: dict[str, Route] = {
    "sliding": Route(min_query=257, short_segment_rows=0),
    "global": Route(min_query=513, short_segment_rows=17),
}


def active_routes() -> dict[str, Route]:
    """The routes for the export GPU: ``ROUTES``, with ``ROUTES_SM89`` over them
    on an SM89 part."""
    if plan_capability() == (8, 9):
        return {**ROUTES, **ROUTES_SM89}
    return ROUTES


def route(window: int, nvfp4: bool = False) -> Route:
    """The route of a sliding layer (``window`` > 0), a global layer, or a
    global layer's NVFP4 storage on the plan's NVFP4 mode (``nvfp4``), on the
    export GPU (``active_routes``)."""
    routes = active_routes()
    if window > 0:
        return routes["sliding"]
    return routes["global_nvfp4" if nvfp4 else "global"]


# The runtime-length kernel's configs by range of the query length T, per layer
# kind: ``(last T or None, the plan's knobs)``, ranges ascending, the last one
# open. These are the tables of Helion's pretuned BF16-KV attention entry
# (pretuned_kernels/bf16_kv_prefill_attention_cute/
# _t_ranges_bf16_kv_prefill_attention_cute_cuda_sm120.py), picked on an RTX 5090,
# the global table over the q4_gs32_zpf16 scratch's one column; a BF16 global
# layer takes it too.
T_RANGE_CONFIGS: dict[str, tuple[tuple[int | None, dict[str, object]], ...]] = {
    "sliding": (
        (
            1023,
            {
                "cute_bf16_kv_attn_bn": 48,
                "cute_bf16_kv_attn_rev": True,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 2,
                "cute_bf16_kv_attn_tail": 16,
            },
        ),
        (
            None,
            {
                "cute_bf16_kv_attn_bn": 16,
                "cute_bf16_kv_attn_rev": True,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 3,
                "cute_bf16_kv_attn_tail": 16,
            },
        ),
    ),
    "global": (
        (
            1023,
            {
                "cute_bf16_kv_attn_bn": 48,
                "cute_bf16_kv_attn_rev": True,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 2,
                "cute_bf16_kv_attn_tail": 16,
            },
        ),
        (
            None,
            {
                "cute_bf16_kv_attn_bn": 32,
                "cute_bf16_kv_attn_rev": True,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 3,
                "cute_bf16_kv_attn_tail": 16,
            },
        ),
    ),
}

# A global layer's NVFP4 storage in the plan's NVFP4 mode: one config for all T
# (the sweep of ROUTES: 32-key blocks with the tail split, 2 CTAs per SM, the
# best single config at every T from 256, within 1% of each step shape's best;
# 48-key blocks 4-5% slower below 1024 rows).
T_RANGE_CONFIGS["global_nvfp4"] = (
    (
        None,
        {
            "cute_bf16_kv_attn_bn": 32,
            "cute_bf16_kv_attn_rev": True,
            "cute_bf16_kv_attn_warps": 4,
            "cute_bf16_kv_attn_ctas": 2,
            "cute_bf16_kv_attn_tail": 16,
        },
    ),
)

# The Helion module of the BF16-KV attention plan. Helion renamed the plan's
# modules and functions from their SM120 names without aliases: each probe takes
# the first name this Helion has, the new one, then the SM120 one.
_PLAN_MODULES = (
    "helion._compiler.cute.bf16_kv_attention",
    "helion._compiler.cute.bf16_kv_attention_sm120",
)
# The position arguments of the plan's layout-agnostic (varlen) spelling, which
# serves a program of several sequences, in the order its source takes them
# after the query, K and V; a plan module with the spelling names them so.
_VARLEN_VECTORS = ("q_start", "q_len", "kv_len", "kv_base", "kv_stride")
# The Helion module whose proof admits the NVFP4 source
# (kernels/nvfp4_kv_attention.py) to the plan, with its probe, by each name.
_NVFP4_PLANS = (
    ("helion._compiler.cute.nvfp4_pool_attention", "plan_nvfp4_pool_attention"),
    (
        "helion._compiler.cute.nvfp4_pool_attention_sm120",
        "plan_nvfp4_pool_attention_sm120",
    ),
)


def kernel_mode(compile_specs: Any) -> str:
    """The mode the compile specs select; without the spec, or with no
    value, ``OFF``. No environment variable sets it: a program's swap is on
    only where its export asked for it (``export_solo --helion-attention``)."""
    mode = (
        next(
            (
                spec.value.decode("utf-8")
                for spec in compile_specs
                if spec.key == COMPILE_SPEC_KEY
            ),
            "OFF",
        )
        .strip()
        .upper()
        or "OFF"
    )
    if mode not in MODES:
        raise ValueError(
            f"Invalid {COMPILE_SPEC_KEY}: {mode}. Expected one of {', '.join(MODES)}."
        )
    return mode


def strict_mode(compile_specs: Any) -> bool:
    """Whether the compile specs (or the environment) select the strict mode:
    ``ON`` or ``1``; ``OFF``, ``0`` or no value is off."""
    value = next(
        (
            spec.value.decode("utf-8")
            for spec in compile_specs
            if spec.key == STRICT_COMPILE_SPEC_KEY
        ),
        os.environ.get(STRICT_ENVIRONMENT_VARIABLE, "OFF"),
    ).upper()
    if value not in ("ON", "1", "OFF", "0", ""):
        raise ValueError(
            f"Invalid {STRICT_COMPILE_SPEC_KEY}: {value}. Expected ON or OFF."
        )
    return value in ("ON", "1")


# The export GPUs the plan runs on, by compute capability: SM120 (12.0: the RTX
# 5080 and 5090), where its configs (T_RANGE_CONFIGS) and routes (ROUTES) were
# picked and tested, and SM89 (8.9: the RTX 4090), which runs the same configs
# (a hill-climb of every knob there found none more than 1% faster) on its own
# routes (ROUTES_SM89). SM100 (10.0) and SM103 (10.3) use their own tiles
# (_range_table) on SM120's routes. The plan module names the GPUs it serves
# (PLAN_CAPABILITIES; SM120 where it names none): the swap runs on a GPU both
# name (missing_helion_plan).
_PLAN_DEVICES: tuple[tuple[int, int], ...] = ((12, 0), (10, 0), (10, 3), (8, 9))
# The export GPUs on which a global layer's packed storage takes the plan over
# the BF16 scratch (triton::kv_scratch decodes its q4_gs32_zpf16 or NVFP4 rows,
# and the plan reads BF16): the plan's GPUs, where those paths were validated.
_SCRATCH_DEVICES: tuple[tuple[int, int], ...] = _PLAN_DEVICES
# The export GPUs on which a global layer's NVFP4 storage takes the plan's NVFP4
# mode, which decodes it in the kernel: SM100, SM103 and SM120 (its
# cvt.rn.f16x2.e2m1x2 is an sm_100 instruction). On another GPU of _PLAN_DEVICES
# such a call keeps sdpa_varlen, by design.
_PACKED_DEVICES: tuple[tuple[int, int], ...] = ((12, 0), (10, 0), (10, 3))


def plan_capability() -> tuple[int, int] | None:
    """The export GPU's compute capability when the plan runs on it
    (``_PLAN_DEVICES``), else None."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return None
    capability = torch.cuda.get_device_capability()
    return capability if capability in _PLAN_DEVICES else None


def _import_first(names: tuple[str, ...]) -> Any:
    """The first module of ``names`` this Helion has, or None when it has none
    of them. A module that is there but fails to import for another reason (no
    CuTe DSL) raises its ImportError."""
    for name in names:
        try:
            return importlib.import_module(name)
        except ImportError as error:
            if error.name is None or not f"{name}.".startswith(f"{error.name}."):
                raise
    return None


def missing_helion_plan(
    segmented: bool = False, capability: tuple[int, int] = (12, 0)
) -> str | None:
    """What the swaps need that this Helion lacks, or None: the BF16-KV
    attention plan on the export GPU's ``capability`` (the module's
    ``PLAN_CAPABILITIES``; SM120 where it names none) with its launch that takes
    the query length at run time, which adds the module's
    ``_runtime_length_holds``, and for a program of several sequences the
    plan's layout-agnostic (varlen) spelling, whose position arguments the
    module names in the order the swap passes them (``_VARLEN_VECTORS``). A
    plan module that fails to import for another reason (no CuTe DSL) is named
    with its error."""
    try:
        module = _import_first(_PLAN_MODULES)
    except ImportError as error:
        return f"Helion's BF16-KV attention plan, which fails to import: {error}"
    if module is None:
        return (
            f"Helion's BF16-KV attention plan ({' or '.join(_PLAN_MODULES)}): this "
            "Helion is too old; update Helion"
        )
    if capability not in getattr(module, "PLAN_CAPABILITIES", ((12, 0),)):
        return (
            f"the plan on compute capability {capability[0]}.{capability[1]} (the "
            "plan module's PLAN_CAPABILITIES), which this Helion does not have"
        )
    if not hasattr(module, "_runtime_length_holds"):
        return (
            "the plan's launch that takes the query length at run time: this "
            "Helion is too old; update Helion"
        )
    if segmented and getattr(module, "_VARLEN_VECTORS", None) != _VARLEN_VECTORS:
        return (
            "the plan's layout-agnostic (varlen) spelling for several sequences "
            "per step: this Helion is too old for programs of several sequences; "
            "update Helion"
        )
    return None


def missing_nvfp4_plan(capability: tuple[int, int] = (12, 0)) -> str | None:
    """What a global layer's NVFP4 storage in a program of several sequences
    needs that this Helion lacks, or None: the plan's NVFP4 mode (a module of
    ``_NVFP4_PLANS`` with its probe)."""
    for name, probe in _NVFP4_PLANS:
        try:
            module = _import_first((name,))
        except ImportError as error:
            return f"Helion's NVFP4-KV attention plan, which fails to import: {error}"
        if module is not None and hasattr(module, probe):
            if capability in getattr(module, "PLAN_CAPABILITIES", ((12, 0),)):
                return None
            return (
                "Helion's NVFP4-KV attention plan on compute capability "
                f"{capability[0]}.{capability[1]}, which it does not serve"
            )
    return "Helion's NVFP4-KV attention plan: this Helion is too old; update Helion"


def _bf16_storage(arguments: dict[str, Any], k: torch.Tensor) -> bool:
    """BF16 storage: the plan reads the call's own K and V."""
    return (
        arguments["kv_format"] == KV_FORMAT_BF16
        and k.dtype == torch.bfloat16
        and k.shape[3] == _HEAD_DIM
    )


def _packed_history(arguments: dict[str, Any], k: torch.Tensor, kv_format: int) -> bool:
    """A global layer's packed storage of ``kv_format``: the plan runs over the
    BF16 scratch ``triton::kv_scratch`` decodes, as ``sdpa_varlen`` does for
    such a layer."""
    fmt = kv_format_spec(kv_format)
    return (
        arguments["kv_format"] == kv_format
        and arguments["window"] == 0
        and arguments["ring"] == 0
        and k.dtype == fmt.storage_dtype
        and k.shape[3] == fmt.row_width(_HEAD_DIM)
    )


def _q4_history(arguments: dict[str, Any], k: torch.Tensor) -> bool:
    """A global layer's q4_gs32_zpf16 storage (``_packed_history``)."""
    return _packed_history(arguments, k, KV_FORMAT_Q4_GS32_ZPF16)


def _nvfp4_history(arguments: dict[str, Any], k: torch.Tensor) -> bool:
    """A global layer's NVFP4 storage (``_packed_history``): a program of one
    sequence reads it over the BF16 scratch, a program of several on the plan's
    NVFP4 mode, which reads the storage itself."""
    return _packed_history(arguments, k, KV_FORMAT_NVFP4)


def _scratch_bytes(rows: int, k: torch.Tensor) -> int:
    """Bytes of a BF16 K + V scratch of ``rows`` rows at ``k``'s kv heads."""
    return 2 * rows * k.shape[2] * _HEAD_DIM * 2


def _whole_pool_refusal(k: torch.Tensor) -> str | None:
    """Why the BF16 scratch ``triton::kv_scratch`` would decode a global
    layer's q4_gs32_zpf16 storage ``k`` into cannot hold the whole pool, or
    None when it can: the pool fits ``sdpa_varlen``'s own scratch rows
    (``_SCRATCH_BYTES``; 131072 at 2 kv heads of 128), or its BF16 K + V take
    at most ``SCRATCH_MAX_BYTES`` (whose offsets then fit int32: 2 GiB of K +
    V is 2**28 elements each). A refused pool's call keeps ``sdpa_varlen``."""
    rows = k.shape[0]
    if rows <= _sdpa_varlen_scratch_rows(k.shape[2], _HEAD_DIM):
        return None
    if _scratch_bytes(rows, k) > SCRATCH_MAX_BYTES:
        return (
            f"needs {_scratch_bytes(rows, k) >> 20} MiB of BF16 scratch, past the "
            f"{SCRATCH_MAX_BYTES >> 20} MiB the swap allocates"
        )
    return None


def _example_refusal(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scratch: bool
) -> str | None:
    """Why the export GPU cannot back the Helion call's operands, or None: its
    capture (``capture_helion_call``) and then its C export (``helion_cute``)
    each allocate real tensors of them, one stage at a time: the query at its
    example length, and K and V whole (a storage view's whole pool, or a packed
    history's BF16 scratch: ``scratch``)."""
    kv = (
        _scratch_bytes(int(k.shape[0]), k)
        if scratch
        else helion_cute.example_bytes((k, v))
    )
    needed = helion_cute.example_bytes((q,)) + kv
    refusal = helion_cute.example_memory_refusal(needed, q.device)
    if refusal is None:
        return None
    return f"its capture and its C export each allocate {refusal}"


def _scratch(arguments: dict[str, Any]) -> dict[str, int] | None:
    """The ``triton::kv_scratch`` arguments of a q4_gs32_zpf16 call, or None:
    a scratch of the whole pool."""
    if arguments["kv_format"] == KV_FORMAT_BF16:
        return None
    return {
        "rows_available": arguments["rows_available"],
        "kv_format": arguments["kv_format"],
        "max_rows": arguments["key"].shape[0],
    }


def length_bounds(t: torch.SymInt) -> tuple[int, int, int | None]:
    """(example, min, max or None) of a dynamic step length."""
    from torch.utils._sympy.numbers import int_oo

    shape_env = t.node.shape_env
    assert shape_env is not None
    bounds = shape_env.bound_sympy(cast(sympy.Expr, t.node.expr))
    low = int(bounds.lower)
    upper = bounds.upper
    high = None if upper == int_oo or not upper.is_finite else int(upper)
    hint = t.node.hint if t.node.hint is not None else low
    return int(hint), low, high


def _dynamic_length(t: object, min_query: int) -> Ineligible | None:
    """None for a dynamic step length the runtime-length launch serves behind
    the torch.cond: the program's runtime size itself (LowerHelionPass exports
    a launch dimension that is the size's symbol, not an expression in it),
    bounded, at least 2 (Helion specializes sizes 0 and 1), and able to reach
    its route's ``min_query`` rows; else why not (a step that never reaches
    them is not the plan's, by design)."""
    if not isinstance(t, torch.SymInt) or not isinstance(t.node.expr, sympy.Symbol):
        return Ineligible(
            f"a dynamic step length {t} that is not the program's runtime size "
            "itself (the exported launch takes a size's own symbol)"
        )
    _, low, high = length_bounds(t)
    if low < DYNAMIC_MIN_SIZE or high is None:
        return Ineligible(
            f"a dynamic step length {t} in [{low}, {high}]: not bounded, or below "
            f"{DYNAMIC_MIN_SIZE} rows"
        )
    if high < min_query:
        return Ineligible(
            f"a dynamic step of at most {high} rows, never the {min_query} the "
            "Helion call starts at",
            by_design=True,
        )
    return None


class Ineligible(NamedTuple):
    """Why the plan does not serve an ``sdpa_varlen`` call. ``by_design``: a
    call the plan is not meant for (a decode-width step, any other static step, a dynamic step that never
    reaches its route's ``min_query`` rows, a global layer's q4_gs32_zpf16
    storage in a program of several sequences, a global block attention, a sliding layer's
    q4_gs32_zpf16 ring, a program of one sequence's q4_gs32_zpf16 pool too
    large for a whole-pool scratch); any other is a call the emitter should have put on
    the plan (``HelionPrefillAttention.report``)."""

    reason: str
    by_design: bool = False


def eligibility(  # noqa: C901
    arguments: dict[str, Any],
) -> tuple[int, float] | Ineligible:
    """``(window, scale)`` when the plan computes the call as ``sdpa_varlen``
    does (module docstring), else the first check it fails. ``arguments``
    (``_arguments``): the call's facts and its tensors' fakes, ``seq_info`` the
    off-graph KV cache's whole table; the call's step is dynamic
    (``_dynamic_length``)."""
    q, k, v, declared = (
        arguments[name] for name in ("query", "key", "value", "seq_info")
    )
    t = q.shape[2]
    window, ring, scale = arguments["window"], arguments["ring"], arguments["scale"]
    rows_available = arguments["rows_available"]
    # seq_info's layout and every integer size first: a changed table (on any
    # axis) is a change to report, whatever else the call is
    if not all(
        isinstance(s, int)
        for s in (q.shape[0], q.shape[1], q.shape[3], *k.shape, *declared.shape)
    ):
        return Ineligible("a symbolic size other than the step's length")
    if (
        declared.dtype != torch.int32
        or declared.dim() != 2
        or declared.shape[1] != SEQ_INFO_WIDTH
    ):
        return Ineligible(
            f"seq_info is {declared.dtype} {list(declared.shape)}, not Int32[S, {SEQ_INFO_WIDTH}] "
            f"({', '.join(SEQ_INFO_FIELDS)}): its layout changed, which "
            "backends/cuda/triton/kernels/seq_info.py and the readers it names must follow"
        )
    # then the calls the plan is never meant for, whatever the step's length: a
    # step-length check must not report them as calls it should have swapped
    if (
        arguments["kv_format"] in (KV_FORMAT_Q4_GS32_ZPF16, KV_FORMAT_NVFP4)
        and isinstance(window, int)
        and isinstance(ring, int)
        and (window > 0 or ring > 0)
    ):
        # the plan reads BF16 K and V: a global layer's packed history through
        # the scratch, never a sliding layer's ring
        return Ineligible(
            f"a sliding layer's {kv_format_spec(arguments['kv_format']).name} ring "
            f"(window {window}, ring {ring})",
            by_design=True,
        )
    # the plan reads a row at seq_info's physical columns times the column
    # stride, as sdpa_varlen does: its K and V layout checks
    try:
        _check_runtime_pitch_kv(k, v)
    except ValueError as error:
        return Ineligible(f"a K and V layout sdpa_varlen refuses: {error}")
    rows = declared.shape[0]
    if not any(rows == batched_sequence_max_segments(n) for n in range(1, rows + 1)):
        return Ineligible(
            f"seq_info has {rows} rows, not batched_sequence_max_segments(n) for any "
            "n: its layout changed, which backends/cuda/triton/kernels/seq_info.py "
            "and the readers it names must follow"
        )
    if rows != batched_sequence_max_segments(1) and _q4_history(arguments, k):
        # triton::kv_scratch decodes the first segment's history
        return Ineligible(
            f"a global layer's q4_gs32_zpf16 storage in a program of several "
            f"sequences (seq_info has {rows} rows)",
            by_design=True,
        )
    if (
        arguments["is_causal"] is not True
        or arguments["context_window"]
        or arguments["symmetric_window"]
    ):
        return Ineligible(
            "non-causal attention, or a context or symmetric window (DFlash's blocks)",
            by_design=True,
        )
    if isinstance(t, int):
        if t <= DECODE_MAX_QUERY:
            return Ineligible(f"a decode-width step of {t} rows", by_design=True)
        return Ineligible(
            f"a static step of {t} rows (the swap serves dynamic steps)",
            by_design=True,
        )
    # a global layer's NVFP4 storage in a program of several sequences runs on
    # the plan's NVFP4 mode (HelionPrefillAttention.decide)
    nvfp4 = rows != batched_sequence_max_segments(1) and _nvfp4_history(arguments, k)
    layer = route(window if isinstance(window, int) else 0, nvfp4)
    if (unserved := _dynamic_length(t, layer.min_query)) is not None:
        return unserved
    if not (
        isinstance(window, int) and isinstance(ring, int) and isinstance(scale, float)
    ):
        return Ineligible("a symbolic window, ring or scale")
    checks: tuple[tuple[bool, str], ...] = (
        (q.dtype == torch.bfloat16, f"a {q.dtype} query"),
        (k.dtype == v.dtype, f"K and V of {k.dtype} and {v.dtype}"),
        (
            tuple(k.shape) == tuple(v.shape),
            f"K and V of shapes {list(k.shape)} and {list(v.shape)}",
        ),
        (k.is_contiguous() and v.is_contiguous(), "a non-contiguous K or V"),
        # the torch.cond needs one output layout in both branches: the Helion
        # call's output is contiguous, sdpa_varlen's the query's
        (q.is_contiguous(), "a dynamic step's non-contiguous query"),
        (q.shape[0] == 1, f"a query batch of {q.shape[0]}"),
        (
            q.shape[1] == _GROUPS * k.shape[2],
            f"{q.shape[1]} q heads over {k.shape[2]} kv heads, not {_GROUPS} per kv head",
        ),
        (q.shape[3] == _HEAD_DIM, f"head dim {q.shape[3]}, not {_HEAD_DIM}"),
        (
            _bf16_storage(arguments, k)
            or _q4_history(arguments, k)
            or _nvfp4_history(arguments, k),
            f"storage of kv_format {arguments['kv_format']} ({k.dtype}, rows of "
            f"{k.shape[3]}), window {window}, ring {ring}: neither BF16 storage nor a "
            "global layer's q4_gs32_zpf16 or NVFP4 storage",
        ),
        (
            rows_available < 0 or rows_available >= k.shape[0],
            f"{rows_available} rows backed of the storage's {k.shape[0]}",
        ),
        (
            (ring == k.shape[0] if window > 0 else ring == 0),
            f"a ring of {ring} over {k.shape[0]} storage rows (window {window})",
        ),
    )
    for passed, reason in checks:
        if not passed:
            return Ineligible(reason)
    # a program of one sequence reads a global layer's q4_gs32_zpf16 or NVFP4
    # storage through a BF16 scratch of the whole pool (several sequences: q4
    # keeps sdpa_varlen, above; the plan's NVFP4 mode reads NVFP4 storage itself)
    if (
        rows == batched_sequence_max_segments(1)
        and (_q4_history(arguments, k) or _nvfp4_history(arguments, k))
        and (refused := _whole_pool_refusal(k)) is not None
    ):
        name = kv_format_spec(arguments["kv_format"]).name
        return Ineligible(
            f"a {name} pool of {k.shape[0]} rows whose scratch {refused}",
            by_design=True,
        )
    return window, scale


_DYNAMIC_KERNELS: dict[tuple[object, ...], tuple[Any, tuple[Any, ...]]] = {}
# Lowerings on several threads build each kernel once.
_KERNELS_LOCK = threading.Lock()


# The seq_info fields the one-segment kernel source reads, each as one
# assignment from the first row: (field, the source's variable, its position in
# seq_info.py).
_SOURCE_FIELDS = (
    ("q_len", "q_len", SEQ_INFO_Q_LEN),
    ("col", "col", SEQ_INFO_COL),
    ("kv_end", "kv_len", SEQ_INFO_KV_END),
)
# The varlen spelling's position arguments but the row stride, in the order of
# _VARLEN_VECTORS, as seq_info's columns: each segment's field by its position in
# seq_info.py (the row stride is the columns field of the first row:
# _varlen_arguments).
_VARLEN_FIELDS = (
    ("q_start", SEQ_INFO_Q_START),
    ("q_len", SEQ_INFO_Q_LEN),
    ("kv_len", SEQ_INFO_KV_END),
    ("kv_base", SEQ_INFO_COL),
)
assert tuple(f for f, _ in _VARLEN_FIELDS) == _VARLEN_VECTORS[:-1]


def plan_source(
    window: int,
    scale: float,
    segmented: bool = False,
    nvfp4: bool = False,
    ring: int = 0,
) -> str:
    """The tensor-only form of the kernel source for ``(window, scale)``,
    checked against ``seq_info.py``'s layout: the one-segment source, and
    Helion's proof of it, read the first row's ``q_len``, ``col`` and
    ``kv_end`` by position, each in one assignment (``_SOURCE_FIELDS``). With
    ``segmented`` it is the varlen spelling (``_varlen_source``; with ``nvfp4``
    the NVFP4 source of a global layer), ``ring`` its ring (a sliding layer's
    rows; 0 on a global layer)."""
    if segmented:
        return _varlen_source(window, scale, ring, nvfp4)
    # Helion is imported only when a program has a call to swap, by name:
    # the CUDA backend's Buck target depends on neither it nor the kernel
    # sources (helion_bf16_kv_attention), which opt-in targets add.
    bf16_kv_attention = importlib.import_module(
        "executorch.backends.cuda.helion.kernels.bf16_kv_attention"
    )

    source = bf16_kv_attention.bf16_kv_prefill_attention_module_source(window, scale)
    problems = []
    for field, variable, position in _SOURCE_FIELDS:
        found = re.findall(
            rf"^\s*{variable} = seq_info\[0, (\d+)\]", source, flags=re.MULTILINE
        )
        if found != [str(position)]:
            where = ", ".join(f"seq_info[0, {f}]" for f in found) or "nowhere"
            problems.append(
                f"{field} ({variable}) from {where}, not seq_info[0, {position}]"
            )
    if problems:
        raise RuntimeError(
            "The BF16-KV attention source (backends/cuda/helion/kernels/"
            f"bf16_kv_attention.py) reads {'; '.join(problems)}, where "
            "backends/cuda/triton/kernels/seq_info.py puts them: the plan and the "
            "off-graph KV cache disagree on seq_info's layout"
        )
    return source


def _varlen_source(
    window: int,
    scale: float,
    ring: int,
    nvfp4: bool = False,
) -> str:
    """The varlen spelling's tensor-only source (with ``nvfp4`` the NVFP4
    source, a global layer's),
    checked to take its position arguments in the order of ``_VARLEN_VECTORS``
    after ``q``, ``k`` and ``v``, to read each once, at its segment (the row
    stride at 0), each in one assignment, and to address a key at pool row
    ``base + slot * stride``: the views ``_varlen_arguments`` passes, columns
    of ``seq_info`` where ``seq_info.py`` puts the fields, are what it reads."""
    if nvfp4:
        nvfp4_kv_attention = importlib.import_module(
            "executorch.backends.cuda.helion.kernels.nvfp4_kv_attention"
        )

        if window or ring:
            raise ValueError("the NVFP4 source is a global layer's")
        source = nvfp4_kv_attention.nvfp4_pool_varlen_prefill_attention_module_source(
            scale
        )
        file, slot = "nvfp4_kv_attention.py", "key"
        kernel = "nvfp4_pool_varlen_prefill_attention"
    else:
        bf16_kv_attention = importlib.import_module(
            "executorch.backends.cuda.helion.kernels.bf16_kv_attention"
        )

        source = bf16_kv_attention.bf16_kv_varlen_prefill_attention_module_source(
            window, ring, scale
        )
        file, slot = "bf16_kv_attention.py", "slot"
        kernel = "bf16_kv_varlen_prefill_attention"
    start = source.index(f"def {kernel}(")
    header = source[start : source.index(") -> torch.Tensor:", start)]
    parameters = tuple(
        re.findall(r"^    (\w+): torch\.Tensor,$", header, flags=re.MULTILINE)
    )
    expected = ("q", "k", "v", *_VARLEN_VECTORS)
    problems = []
    if parameters != expected:
        problems.append(f"takes ({', '.join(parameters)}), not ({', '.join(expected)})")
    for name in _VARLEN_VECTORS:
        index = "0" if name == "kv_stride" else "seg"
        found = re.findall(rf"^\s*\w+ = {name}\[(\w+)\]$", source, flags=re.MULTILINE)
        if found != [index]:
            where = ", ".join(f"{name}[{f}]" for f in found) or "nowhere"
            problems.append(f"reads {name} at {where}, not {name}[{index}]")
    if not re.search(
        rf"^\s*row = base \+ {slot} \* stride$", source, flags=re.MULTILINE
    ):
        problems.append(
            f"addresses its keys elsewhere than at row base + {slot} * stride"
        )
    if problems:
        raise RuntimeError(
            f"The varlen attention source (backends/cuda/helion/kernels/{file}) "
            f"{'; '.join(problems)}: the swap passes seq_info's columns "
            "(backends/cuda/triton/kernels/seq_info.py) and the cache's physical "
            "columns in that order"
        )
    return source


def _tensor_only_source(
    window: int,
    scale: float,
    segmented: bool = False,
    nvfp4: bool = False,
    ring: int = 0,
) -> Callable[..., torch.Tensor]:
    """The tensor-only form of the kernel source for ``(window, scale)``
    (``plan_source``), loaded from its file in a directory this process owns
    (Helion reads a kernel's source from its file on each bind)."""
    global _SOURCE_DIRECTORY
    source = plan_source(window, scale, segmented, nvfp4, ring)
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    name = f"executorch_helion_attention_{digest}"
    with _SOURCE_LOCK:
        if name not in _SOURCE_MODULES:
            if _SOURCE_DIRECTORY is None:
                _SOURCE_DIRECTORY = Path(
                    tempfile.mkdtemp(prefix="executorch_helion_attention_")
                )
                atexit.register(shutil.rmtree, _SOURCE_DIRECTORY, ignore_errors=True)
            path = _SOURCE_DIRECTORY / f"bf16_kv_attention_{digest}.py"
            path.write_text(source)
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            # The module is registered while it executes (its kernel's
            # annotations name it) and removed if that fails; callers read
            # it only from _SOURCE_MODULES, after it ran.
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                del sys.modules[name]
                raise
            _SOURCE_MODULES[name] = module
        kernel = "bf16_kv_prefill_attention"
        if segmented:
            kernel = (
                "nvfp4_pool_varlen_prefill_attention"
                if nvfp4
                else "bf16_kv_varlen_prefill_attention"
            )
        return getattr(_SOURCE_MODULES[name], kernel)


def dynamic_attention_kernel(
    window: int,
    scale: float,
    low: int,
    high: int,
    segmented: bool = False,
    nvfp4: bool = False,
    ring: int = 0,
) -> tuple[Any, tuple[tuple[int, int | None], ...]]:
    """The runtime-length Helion kernel of the tensor-only form for ``(window,
    scale)`` and the ranges of T it serves, ``(first, last or None)`` in the
    order of its configs: one config per range of ``T_RANGE_CONFIGS`` (of the
    layer kind) that meets ``[low, high]``, neighbouring ranges of one config
    merged, since each range compiles a launch. The first range starts at
    ``low``, so the ranges cover the program's T although the torch.cond sends
    T below its route's ``min_query`` to sdpa_varlen. ``segmented``: the source's
    varlen spelling (a program of several sequences), with ``ring`` its ring (a
    sliding layer's rows); ``nvfp4``: the NVFP4 source."""
    key = (plan_capability(), window, scale, low, high, segmented, nvfp4, ring)
    with _KERNELS_LOCK:
        if key not in _DYNAMIC_KERNELS:
            helion = importlib.import_module("helion")

            ranges: list[tuple[int, int | None]] = []
            configs: list[dict[str, object]] = []
            first = low
            for last, range_knobs in _range_table(window, nvfp4):
                if last is not None and last < first:
                    continue
                config = {**_CONFIG, **range_knobs}
                end = None if last is None or last >= high else last
                if configs and configs[-1] == config:
                    ranges[-1] = (ranges[-1][0], end)
                else:
                    ranges.append((first, end))
                    configs.append(config)
                if end is None:
                    break
                first = end + 1
            _DYNAMIC_KERNELS[key] = (
                helion.kernel(
                    _tensor_only_source(window, scale, segmented, nvfp4, ring),
                    backend="cute",
                    static_shapes=False,
                    configs=[helion.Config(**c) for c in configs],
                ),
                tuple(ranges),
            )
        return _DYNAMIC_KERNELS[key]


def _range_table(
    window: int, nvfp4: bool = False
) -> tuple[tuple[int | None, dict[str, object]], ...]:
    """The layer kind's ranges of ``T_RANGE_CONFIGS`` (``nvfp4``: a global
    layer's NVFP4 storage on the plan's NVFP4 mode)."""
    if plan_capability() in ((10, 0), (10, 3)):
        # SM100 and SM103 fit three 4-warp CTAs per SM with either two stages of
        # 32 packed keys (41 KiB/CTA) or 48 BF16 keys (48 KiB/CTA).
        return (
            (
                None,
                {
                    "cute_bf16_kv_attn_bn": 32 if nvfp4 else 48,
                    "cute_bf16_kv_attn_rev": True,
                    "cute_bf16_kv_attn_warps": 4,
                    "cute_bf16_kv_attn_ctas": 3,
                    "cute_bf16_kv_attn_tail": 32,
                },
            ),
        )
    if nvfp4:
        return T_RANGE_CONFIGS["global_nvfp4"]
    return T_RANGE_CONFIGS["sliding" if window > 0 else "global"]


class _HelionCall(torch.nn.Module):
    def __init__(self, kernel: Callable[..., torch.Tensor]) -> None:
        super().__init__()
        self.kernel = kernel

    def forward(self, q, k_cache, v_cache, seq_info):
        return self.kernel(q, k_cache, v_cache, seq_info)


class _VarlenHelionCall(torch.nn.Module):
    """``_HelionCall`` of the varlen spelling: the query, the flat K and V and
    the position arguments (``_VARLEN_VECTORS``)."""

    def __init__(self, kernel: Callable[..., torch.Tensor]) -> None:
        super().__init__()
        self.kernel = kernel

    def forward(self, q, k, v, q_start, q_len, kv_len, kv_base, kv_stride):
        return self.kernel(q, k, v, q_start, q_len, kv_len, kv_base, kv_stride)


def _output_ancestors(graph_module: GraphModule) -> set[Node]:
    """The call_function nodes the output is computed from."""
    needed: set[Node] = set()
    pending = list(graph_module.graph.output_node().all_input_nodes)
    while pending:
        n = pending.pop()
        if n.op == "call_function" and n not in needed:
            needed.add(n)
            pending.extend(n.all_input_nodes)
    return needed


def capture_helion_call(
    kernel: Any,
    fakes: tuple[torch.Tensor, ...],
    t_bounds: tuple[int, int, int | None],
) -> GraphModule:
    """The graph strict ``torch.export`` records for ``kernel`` alone on CUDA
    tensors like ``fakes``, the query's length dynamic within ``t_bounds``
    (example, min, max): placeholders, one Helion call and its getitem."""
    # Strict export resets Dynamo's side tables, which the program being
    # lowered indexes into (keep_triton_side_tables).
    with unset_fake_temporarily(), keep_triton_side_tables():
        hint, low, high = t_bounds
        q = fakes[0]
        examples = (
            torch.empty((q.shape[0], hint, q.shape[2]), dtype=q.dtype, device="cuda"),
            *(
                torch.empty_strided(
                    tuple(f.shape), f.stride(), dtype=f.dtype, device="cuda"
                )
                for f in fakes[1:]
            ),
        )
        t = torch.export.Dim("helion_attention_t", min=low, max=high)
        dynamic_shapes = ({1: t}, *[None] * (len(examples) - 1))
        call = (_HelionCall if len(examples) == 4 else _VarlenHelionCall)(kernel)
        program = torch.export.export(
            call, examples, dynamic_shapes=dynamic_shapes, strict=True
        )
        allocated = sum(e.untyped_storage().nbytes() for e in examples)
        del examples
    graph_module = program.graph_module
    del program
    if allocated:
        # Return the examples' memory (a whole-pool K and V scratch is 1 GiB at
        # a 1M-token pool; strict export holds about twice that at its peak) to
        # the device: the caching allocator would otherwise keep it reserved
        # through the rest of the export, the AOTI compile included.
        torch.cuda.empty_cache()
    needed = _output_ancestors(graph_module)
    calls = [n for n in needed if str(n.target) in HELION_HOP_NAMES]
    # a dynamic capture also reads the query's runtime size and stride
    others = [
        n
        for n in needed
        if n not in calls and n.target not in (operator.getitem, *_LAYOUT_READS)
    ]
    if len(calls) != 1 or others:
        raise RuntimeError(
            f"Expected one Helion call from exporting {kernel.name}, got "
            f"{len(calls)} and other nodes {[str(n.target) for n in others]}"
        )
    return graph_module


_LAYOUT_READS = (torch.ops.aten.sym_size.int, torch.ops.aten.sym_stride.int)


def _with_layout(output_spec: Any, output: torch.Tensor) -> Any:
    """The captured output spec with the call's own output sizes and strides (a
    dynamic capture records its own symbols)."""
    leaves = output_spec["leaf_specs"]
    if [leaf["type"] for leaf in leaves] != ["tensor"]:
        raise RuntimeError("The captured Helion call must have one tensor output")
    leaf = {**leaves[0], "shape": list(output.shape), "stride": list(output.stride())}
    return {**output_spec, "leaf_specs": [leaf]}


def _arguments(
    call: PrefillAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_info: torch.Tensor,
) -> dict[str, Any]:
    """The ``sdpa_varlen`` call's arguments by name: the facts, and the
    tensors' fakes the decomposition is traced on."""
    return {
        "query": q,
        "key": k,
        "value": v,
        "seq_info": seq_info,
        "scale": call.scale,
        "is_causal": call.causal,
        "window": call.window,
        "ring": call.ring_rows,
        "rows_available": -1,
        "kv_format": kv_format_id(call.kv_dtype),
        "context_window": call.context_window,
        "symmetric_window": call.symmetric_window,
    }


def _pinned(x: torch.Tensor) -> torch.Tensor:
    """``x`` pinned to its layout, for a torch.cond operand. Inductor lowers
    each branch for the operands' fakes, so its kernels read an operand with
    the fake's strides (the strides a branch's ``sdpa_varlen`` or Helion call
    bakes in), but it realizes the operand itself in whatever layout its
    producer prefers: a query that a kernel writes in ``[T, H, D]`` order (a
    NoPE layer's q norm and transpose) would be read as the ``[H, T, D]`` its
    fake says. ``inductor_force_stride_order`` makes Inductor give the operand
    the fake's stride order, at no cost for a view of a graph input (the KV
    storage, ``seq_info``) or a buffer already in that order, and with a copy
    otherwise. A symbolic stride (the query's head stride ``T * D``) is
    computed from the sizes, which Inductor lowers, so the operand must be
    contiguous."""
    stride = list(x.stride())
    if not all(isinstance(s, int) for s in stride):
        if not x.is_contiguous():
            raise NotImplementedError(
                f"a torch.cond operand with symbolic strides must be contiguous: "
                f"{x.shape} {x.stride()}"
            )
        stride, running = [], 1
        for size in reversed(x.shape):
            stride.insert(0, running)
            running = running * size
    return torch.ops.prims.inductor_force_stride_order(x, stride)


# The seq_info fields the plan reads: (q_start, q_len, col, kv_end). A wider
# table (the runtime's physical columns after them) reaches it as a contiguous
# copy of those fields.
_PLAN_INFO_WIDTH = SEQ_INFO_KV_END + 1


def _plan_info(info: torch.Tensor) -> torch.Tensor:
    """``info``'s fields the plan reads, contiguous: ``info`` itself at the
    plan's width, else a copy through ``index_select`` (no view: a quantized
    store's decomposition is traced functionalized, which spells a view as a
    copy op AOTInductor may have no kernel for)."""
    if info.shape[1] == _PLAN_INFO_WIDTH:
        return info
    fields = torch.arange(_PLAN_INFO_WIDTH, device=info.device)
    return info.index_select(1, fields)


def _varlen_arguments(
    k: torch.Tensor, v: torch.Tensor, seq_info: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """The varlen spelling's arguments after the query, all views (no copy):
    the K and V storage as flat ``[rows * columns, H_kv, row]`` rows,
    ``seq_info``'s columns of the position arguments (``_VARLEN_FIELDS``), and
    the columns field of its first row, the cache's physical columns, as the
    row stride: the runtime grows and compacts a program of several sequences'
    columns under the declared ones, and writes their number there."""
    flat = tuple(x.view(-1, *x.shape[2:]) for x in (k, v))
    fields = tuple(seq_info.select(1, position) for _, position in _VARLEN_FIELDS)
    stride = seq_info[0, SEQ_INFO_COLUMNS : SEQ_INFO_COLUMNS + 1]
    return (*flat, *fields, stride)


# q_len's place among the Helion call's tensors (the query, K, V, then
# _VARLEN_VECTORS)
_VARLEN_Q_LEN = 3 + [f for f, _ in _VARLEN_FIELDS].index("q_len")
# The view ops a functionalized trace spells as copies, by their copies.
_COPY_VIEWS = {
    torch.ops.aten.select_copy.int: torch.ops.aten.select.int,
    torch.ops.aten.slice_copy.Tensor: torch.ops.aten.slice.Tensor,
    torch.ops.aten.view_copy.default: torch.ops.aten.view.default,
}


def _views_of_copies(call: Node) -> bool:
    """Spell the copy ops that make the Helion call ``call``'s tensors from
    the torch.cond branch's operands as the views they are, where nothing but
    such ops and the call reads them; whether any changed. A quantized store's
    decomposition is traced functionalized, whose torch.cond branches spell a
    view as a copy: of seq_info's columns, AOTInductor would have no kernel
    for, and of the storage's flat rows, a copy of the whole storage. The call
    only reads them, so the views give it the same values with no copy."""
    views = set(_COPY_VIEWS.values())
    changed = False
    tensor_args = cast(dict[str, Any], call.kwargs["tensor_args"])
    pending = list(tensor_args.values())
    while pending:
        node = pending.pop()
        view = _COPY_VIEWS.get(_aten(node))
        if view is None or any(
            user is not call and _aten(user) not in (*_COPY_VIEWS, *views)
            for user in node.users
        ):
            continue
        node.target = view
        changed = True
        pending.append(node.args[0])
    return changed


def _aten(node: Node) -> Any:
    """``node``'s ATen operator (an edge operator's too)."""
    if isinstance(node.target, torch._ops.OpOverload):
        return node.target
    return getattr(node.target, "_op", node.target)


def _is_plan_info(node: Node) -> bool:
    """Whether ``node`` is a copy ``_plan_info`` made of a table."""
    if (
        node.op != "call_function"
        or _aten(node) is not torch.ops.aten.index_select.default
    ):
        return False
    index = node.args[2]
    return bool(
        node.args[1] == 1
        and isinstance(index, Node)
        and _aten(index) in (torch.ops.aten.arange.default, torch.ops.aten.arange.start)
        and index.args[-1] == _PLAN_INFO_WIDTH
    )


class Swap(NamedTuple):
    """A call the emitter puts on the plan: the plan's ``(window, scale)``, its
    kind (``sliding`` or ``global``, ``_q4`` or ``_nvfp4`` over a packed
    storage's scratch, ``_nvfp4_fused`` over an NVFP4 storage itself,
    ``_dynamic`` behind a torch.cond on T), whether the program has several
    sequences (the source's varlen spelling), and whether the plan's NVFP4
    mode reads a global layer's NVFP4 storage."""

    window: int
    scale: float
    kind: str
    segmented: bool = False
    nvfp4: bool = False

    @property
    def route(self) -> Route:
        return route(self.window, self.nvfp4)

    @property
    def short_segment_rows(self) -> int:
        """The rows below which a segment of a segmented call keeps
        ``sdpa_varlen`` beside the Helion call (its route's; 0: none)."""
        return self.route.short_segment_rows if self.segmented else 0


class Decision(NamedTuple):
    """What the emitter chose for a layer's call: ``swap``, or why it kept
    ``sdpa_varlen`` (``Ineligible``)."""

    layer_id: int
    swap: Swap | None
    kept: Ineligible | None = None


class HelionPrefillAttention:
    """``LowerOffGraphKVPass``'s prefill-attention emitter in the ``ON`` mode
    (module docstring); ``FinishHelionPrefillAttentionPass`` reports what
    it chose. ``strict`` (``strict_mode``) and the target platform
    (``CudaBackend``'s ``platform`` compile spec)."""

    def __init__(
        self, strict: bool = False, target_platform: str | None = None
    ) -> None:
        self.strict = strict
        self.target_platform = target_platform
        self.decisions: list[Decision] = []
        self.counts: Counter[str] = Counter()
        # Captures by kernel and call layout: every layer of a kind has the
        # same one.
        self._captured: dict[tuple[object, ...], GraphModule] = {}
        # Per Helion kernel: its ranges of T and the parameters it reads at
        # the start of their allocations.
        self._launches: dict[int, tuple[tuple[Any, ...], tuple[str, ...]]] = {}
        self._environment: tuple[tuple[int, int] | None, str | None] | None = None
        self._missing: dict[bool, str | None] = {}
        self._unswapped: tuple[str, int] | None = None
        # The global layers' BF16 scratches: (format, rows, bytes) -> calls.
        self._scratches: Counter[tuple[str, int, int]] = Counter()

    @classmethod
    def from_compile_specs(
        cls, compile_specs: Any, target_platform: str | None = None
    ) -> HelionPrefillAttention | None:
        """The emitter the compile specs select (``kernel_mode``,
        ``strict_mode``), or None in the ``OFF`` mode. A program without the
        off-graph KV cache's manifest compile spec has no call the emitter
        serves: it gets none, and its mode is not read."""
        if not any(spec.key == OFFGRAPH_KV_COMPILE_SPEC for spec in compile_specs):
            return None
        if kernel_mode(compile_specs) == "OFF":
            return None
        return cls(strict_mode(compile_specs), target_platform)

    def environment(self) -> tuple[tuple[int, int] | None, str | None]:
        """The export GPU's capability (``plan_capability``), and why the plan
        cannot run for this export, or None."""
        if self._environment is None:
            capability = plan_capability()
            unserved = None
            if self.target_platform == "windows":
                unserved = (
                    "the target is Windows, for which LowerHelionPass compiles no "
                    "CuTe kernel"
                )
            elif capability is None:
                unserved = (
                    "the export GPU is not one the plan runs on (_PLAN_DEVICES: an "
                    "SM100, SM103, SM120 or SM89 part)"
                )
            self._environment = (capability, unserved)
        return self._environment

    def missing(self, segmented: bool, capability: tuple[int, int]) -> str | None:
        """What the swaps need that this Helion lacks (``missing_helion_plan``,
        ``require_cute_export``), or None."""
        if segmented not in self._missing:
            missing = missing_helion_plan(segmented, capability)
            if missing is None:
                try:
                    require_cute_export("The Helion attention swap")
                except RuntimeError as error:
                    missing = str(error)
            self._missing[segmented] = missing
        return self._missing[segmented]

    def decide(
        self,
        call: PrefillAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_info: torch.Tensor,
    ) -> Swap | Ineligible:
        """The swap of the call, or why it keeps ``sdpa_varlen``."""
        capability, unserved = self.environment()
        if unserved is not None:
            self._unswapped = (unserved, logging.INFO)
            return Ineligible(unserved, by_design=True)
        assert capability is not None
        arguments = _arguments(call, q, k, v, seq_info)
        picked = eligibility(arguments)
        if isinstance(picked, Ineligible):
            return picked
        window, scale = picked
        # a program of several sequences: the varlen spelling
        segmented = seq_info.shape[0] != batched_sequence_max_segments(1)
        # a global layer's NVFP4 storage in a program of several sequences:
        # the plan's NVFP4 mode reads the packed storage itself
        nvfp4 = segmented and _nvfp4_history(arguments, k)
        kind = "sliding" if window > 0 else "global"
        if nvfp4:
            if capability not in _PACKED_DEVICES:
                # by design, before any other check of the NVFP4 storage and
                # before the NVFP4 mode is probed
                return Ineligible(
                    f"a global layer's packed storage on compute capability "
                    f"{capability[0]}.{capability[1]} (the plan's packed paths run on "
                    "SM100, SM103 and SM120)",
                    by_design=True,
                )
            if k.storage_offset() != 0 or v.storage_offset() != 0:
                # the plan's launcher does not stage the packed views
                return Ineligible(
                    "a global layer's NVFP4 storage that does not start at its "
                    "allocation"
                )
            if importlib.util.find_spec("helion") is not None:
                missing = missing_nvfp4_plan(capability)
                if missing is not None:
                    return Ineligible(
                        "a global layer's NVFP4 storage in a program of several "
                        f"sequences needs {missing}"
                    )
            kind += "_nvfp4_fused"
        elif _scratch(arguments) is not None:
            kind += "_nvfp4" if arguments["kv_format"] == KV_FORMAT_NVFP4 else "_q4"
        if kind not in ("sliding", "global") and capability not in _SCRATCH_DEVICES:
            return Ineligible(
                f"a global layer's packed storage on compute capability "
                f"{capability[0]}.{capability[1]} (the plan reads its BF16 scratch "
                "on SM100, SM103, SM120 and SM89)",
                by_design=True,
            )
        missing = self.missing(segmented, capability)
        if missing is not None:
            self._unswapped = (f"the swaps need {missing}", logging.WARNING)
            return Ineligible(f"the swaps need {missing}")
        # the varlen spelling's ring: a sliding layer's rows
        ring = int(k.shape[0]) if segmented and window > 0 else 0
        # the capture and the C export each back the operands whole
        unbacked = _example_refusal(q, k, v, kind.endswith(("_q4", "_nvfp4")))
        if unbacked is not None:
            return Ineligible(unbacked)
        plan_source(window, scale, segmented, nvfp4, ring)
        return Swap(window, scale, kind, segmented, nvfp4)

    def __call__(
        self,
        call: PrefillAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_info: torch.Tensor,
    ) -> torch.Tensor:
        picked = self.decide(call, q, k, v, seq_info)
        if isinstance(picked, Ineligible):
            self.decisions.append(Decision(call.layer_id, None, picked))
            return sdpa_varlen_attention(call, q, k, v, seq_info)
        self.decisions.append(Decision(call.layer_id, picked))
        self.counts[picked.kind] += 1
        if not picked.nvfp4 and call.kv_dtype != "bf16":
            rows = k.shape[0]
            self._scratches[
                (
                    kv_format_spec(kv_format_id(call.kv_dtype)).name,
                    rows,
                    _scratch_bytes(rows, k),
                )
            ] += 1
        return self._emit(call, picked, q, k, v, seq_info)

    def _capture(
        self,
        kernel: Any,
        swap: Swap,
        fakes: tuple[torch.Tensor, ...],
        t_bounds: tuple[int, int, int | None],
    ) -> tuple[Any, dict[str, Any], tuple[str, ...]]:
        """The Helion call ``capture_helion_call`` records for ``kernel`` on
        operands like ``fakes`` (the query's ``[H_q, T, D]``, K, V and
        ``seq_info``): its higher-order op, its arguments but the tensors, and
        its tensor parameters in the order of ``fakes`` (the varlen spelling's: the
        query's, the flat K and V and the position arguments). The capture runs
        outside the decomposition's trace: no proxy or fake mode, and no
        functorch transform (a quantized store's decomposition is traced under
        ``torch.func.functionalize``)."""
        with disable_proxy_modes_tracing(), unset_fake_temporarily(), temporarily_clear_interpreter_stack():
            layout = (
                swap.window,
                swap.scale,
                swap.segmented,
                swap.nvfp4,
                t_bounds,
                tuple((tuple(f.shape), f.stride(), f.dtype) for f in fakes[1:]),
            )
            if layout not in self._captured:
                self._captured[layout] = capture_helion_call(kernel, fakes, t_bounds)
        captured = self._captured[layout]
        (hop,) = [n for n in captured.graph.nodes if str(n.target) in HELION_HOP_NAMES]
        placeholders = [n for n in captured.graph.nodes if n.op == "placeholder"]
        names = {node: name for name, node in hop.kwargs["tensor_args"].items()}
        if len(placeholders) != len(fakes) or set(names) != set(placeholders):
            raise RuntimeError("The captured Helion call has unexpected inputs")
        others = {k: v for k, v in hop.kwargs.items() if k != "tensor_args"}
        return hop.target, others, tuple(names[p] for p in placeholders)

    def _emit(  # noqa: C901
        self,
        call: PrefillAttention,
        swap: Swap,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_info: torch.Tensor,
    ) -> torch.Tensor:
        """``torch.cond(T >= min_query, helion, sdpa_varlen)``, traced: the
        Helion branch the runtime-length call (one launch per range of T) on a
        contiguous copy of the query and, in a program of one sequence, the K
        and V storage views (or, with a scratch, the BF16 scratch
        ``triton::kv_scratch`` decodes the history into, and its copy of
        ``seq_info``) and ``seq_info``'s fields the plan reads; in a program of
        several sequences, the varlen spelling's arguments
        (``_varlen_arguments``: the storage as flat rows, ``seq_info``'s
        columns and the columns field of its first row, all views). A segmented
        call with short segments (``Swap.short_segment_rows``) keeps them on
        ``sdpa_varlen`` beside it: the Helion call reads ``q_len`` with the
        short segments' 0, ``sdpa_varlen`` a copy of ``seq_info`` with only
        those, and the two outputs (each zero on the rows the other covers) are
        added. The operands are pinned to their layouts (``_pinned``)."""
        t = q.shape[2]
        t_bounds = length_bounds(cast(torch.SymInt, t))
        _, low, high = t_bounds
        assert high is not None
        ring = int(k.shape[0]) if swap.segmented and swap.window > 0 else 0
        kernel, m_ranges = dynamic_attention_kernel(
            swap.window, swap.scale, low, high, swap.segmented, swap.nvfp4, ring
        )
        scratch = None if swap.nvfp4 else _scratch(_arguments(call, q, k, v, seq_info))
        with disable_proxy_modes_tracing(), unset_fake_temporarily():
            keys = k
            if scratch is not None:
                # the plan's K and V: the [R, 1, H_kv, D] BF16 scratch of the
                # whole pool
                keys = torch.empty(
                    (k.shape[0], 1, k.shape[2], _HEAD_DIM),
                    dtype=torch.bfloat16,
                    device="meta",
                )
            fakes = (
                torch.empty(
                    (q.shape[1], t_bounds[0], q.shape[3]), dtype=q.dtype, device="meta"
                ),
                *(
                    torch.empty_strided(
                        tuple(int(s) for s in x.shape),
                        tuple(int(s) for s in x.stride()),
                        dtype=x.dtype,
                        device="meta",
                    )
                    for x in (keys, keys)
                ),
                # the fields the plan reads
                torch.empty(
                    (seq_info.shape[0], _PLAN_INFO_WIDTH),
                    dtype=seq_info.dtype,
                    device="meta",
                ),
            )
            if swap.segmented:
                # the varlen spelling's arguments (_varlen_arguments) of K, V
                # and seq_info laid out as the program's
                fakes = (
                    fakes[0],
                    *_varlen_arguments(
                        *(
                            torch.empty_strided(
                                tuple(int(s) for s in x.shape),
                                tuple(int(s) for s in x.stride()),
                                dtype=x.dtype,
                                device="meta",
                            )
                            for x in (k, v, seq_info)
                        )
                    ),
                )
                if swap.short_segment_rows:
                    # the Helion call's q_len: a new vector, the short
                    # segments' 0
                    fakes = (
                        *fakes[:_VARLEN_Q_LEN],
                        torch.empty_like(
                            fakes[_VARLEN_Q_LEN], memory_format=torch.contiguous_format
                        ),
                        *fakes[_VARLEN_Q_LEN + 1 :],
                    )
        hop, kwargs, parameters = self._capture(kernel, swap, fakes, t_bounds)
        # The query's copy and the K and V it reads start their allocations:
        # the storage views (the off-graph KV storage itself, or the quantized
        # store's functional output) or the scratch's fresh allocations.
        self._launches[kwargs["kernel_idx"]] = (m_ranges, parameters[:3])
        short_rows = swap.short_segment_rows

        def helion(q, k, v, seq_info, *plan_info):
            if swap.segmented:
                # views (a quantized store's functionalized trace spells them as
                # copies, which the finish pass spells as views again)
                arguments = list(_varlen_arguments(k, v, seq_info))
                short_info = None
                if short_rows:
                    q_len = arguments[_VARLEN_Q_LEN - 1]
                    short = q_len < short_rows
                    zero = torch.zeros_like(q_len)
                    arguments[_VARLEN_Q_LEN - 1] = torch.where(short, zero, q_len)
                    short_info = seq_info.select_scatter(
                        torch.where(short, q_len, zero), 1, SEQ_INFO_Q_LEN
                    )
                query = q.view(q.shape[1:]).clone(memory_format=torch.contiguous_format)
                tensors = dict(zip(parameters, (query, *arguments)))
                out = hop(
                    tensor_args=tensors,
                    **{
                        **kwargs,
                        "output_spec": _with_layout(kwargs["output_spec"], query),
                    },
                )[0].unsqueeze(0)
                if short_info is not None:
                    out = out + sdpa_varlen_attention(call, q, k, v, short_info)
                return (out,)
            keys, values = k, v
            # the plan's fields of the off-graph seq_info: the shared copy
            # (wider tables), or the table itself
            info = plan_info[0] if plan_info else seq_info
            if scratch is not None:
                keys, values, scratch_info = torch.ops.triton.kv_scratch(
                    k,
                    v,
                    seq_info,
                    _HEAD_DIM,
                    scratch["rows_available"],
                    scratch["kv_format"],
                    scratch["max_rows"],
                )
                info = _plan_info(scratch_info)
            short_info = None
            if short_rows:
                q_len = info.select(1, SEQ_INFO_Q_LEN)
                short = q_len < short_rows
                zero = torch.zeros_like(q_len)
                info = info.select_scatter(
                    torch.where(short, zero, q_len), 1, SEQ_INFO_Q_LEN
                )
                short_info = seq_info.select_scatter(
                    torch.where(short, q_len, zero), 1, SEQ_INFO_Q_LEN
                )
            # a view, not a select: a quantized store's decomposition is traced
            # functionalized, which spells a select as select_copy, an op
            # AOTInductor has no kernel for
            query = q.view(q.shape[1:]).clone(memory_format=torch.contiguous_format)
            tensors = dict(zip(parameters, (query, keys, values, info)))
            out = hop(
                tensor_args=tensors,
                **{**kwargs, "output_spec": _with_layout(kwargs["output_spec"], query)},
            )[0].unsqueeze(0)
            if short_info is not None:
                out = out + sdpa_varlen_attention(call, q, k, v, short_info)
            return (out,)

        def plain(q, k, v, seq_info, *plan_info):
            return (sdpa_varlen_attention(call, q, k, v, seq_info),)

        # the branches return tuples, as torch.cond's do (Inductor lowers a
        # cond whose branches return a tuple of tensors); a seq_info wider than
        # the plan's fields also passes their copy, which the finish pass
        # shares across the forward's calls (_share_plan_info)
        tables = (seq_info,)
        if (
            not swap.segmented
            and seq_info.shape[1] != _PLAN_INFO_WIDTH
            and scratch is None
        ):
            tables = (seq_info, _plan_info(seq_info))
        operands = tuple(_pinned(x) for x in (q, k, v, *tables))
        return torch.ops.higher_order.cond(
            t >= swap.route.min_query, helion, plain, operands
        )[0]

    def finish(self, exported_program: Any) -> Any:
        """Name each Helion call's aligned operands, its K and V as disjoint
        (the runtime's storage views, whose declared span may run past their
        allocation over other tensors they never touch), and its ranges of T;
        then report what the emitter chose: per layer at INFO level (a call
        kept for a reason other than the plan's design, a warning), the scratch
        choices, and one summary line. The strict mode raises for a call kept
        for such a reason, when the plan cannot run (the export GPU, the target
        or Helion); a method with no attention call passes."""
        self._share_plan_info(exported_program.graph_module)
        for module in exported_program.graph_module.modules():
            if not isinstance(module, GraphModule):
                continue
            for node in module.graph.nodes:
                if str(node.target) not in HELION_HOP_NAMES:
                    continue
                launch = self._launches.get(node.kwargs.get("kernel_idx"))
                if launch is None:
                    continue
                m_ranges, aligned = launch
                if _views_of_copies(node):
                    module.recompile()
                tensors = node.kwargs["tensor_args"]
                node.meta[ALIGNED_OPERANDS_META] = frozenset(
                    tensors[name].name for name in aligned
                )
                # K and V: read-only, and no other operand lies in their rows
                node.meta[DISJOINT_OPERANDS_META] = frozenset(
                    tensors[name].name for name in aligned[1:3]
                )
                node.meta[M_RANGES_META] = m_ranges
        self.report()
        return exported_program

    @staticmethod
    def _share_plan_info(graph_module: GraphModule) -> None:
        """One copy of the plan's seq_info fields per forward: the calls'
        copies of one table (``_plan_info``) become its first."""
        first: dict[Node, Node] = {}
        graph = graph_module.graph
        for node in list(graph.nodes):
            if not _is_plan_info(node):
                continue
            table = node.args[0]
            if table not in first:
                first[table] = node
                continue
            node.replace_all_uses_with(first[table])
            graph.erase_node(node)
        if first:
            graph.eliminate_dead_code()
            graph_module.recompile()

    def report(self) -> None:
        """The report of ``finish``."""
        if self._unswapped is not None:
            reason, level = self._unswapped
            message = (
                f"helion_attention_swap: {reason}; every call keeps " "sdpa_varlen"
            )
            if self.strict:
                raise RuntimeError(f"{message}\n(the strict mode is on)")
            logger.log(level, message)
            return
        swaps = [d for d in self.decisions if d.swap is not None]
        problems = [
            d for d in self.decisions if d.kept is not None and not d.kept.by_design
        ]
        for decision in self.decisions:
            if decision.swap is not None:
                swap = decision.swap
                short = swap.short_segment_rows
                logger.info(
                    "helion_attention_swap: layer %d: %s on the plan from %d rows%s",
                    decision.layer_id,
                    swap.kind,
                    swap.route.min_query,
                    (
                        f", its segments of fewer than {short} rows on sdpa_varlen"
                        if short
                        else ""
                    ),
                )
            elif decision.kept is not None:
                logger.log(
                    logging.INFO if decision.kept.by_design else logging.WARNING,
                    "helion_attention_swap: layer %d: sdpa_varlen: %s%s",
                    decision.layer_id,
                    decision.kept.reason,
                    " (by design)" if decision.kept.by_design else "",
                )
        self._report_scratch()
        lines = []
        if problems:
            lines.append(
                f"{len(problems)} attention calls keep sdpa_varlen for a reason other "
                f"than the plan's design ({len(swaps)} are on the plan):"
            )
            lines.extend(
                f"  layer {d.layer_id}: {d.kept.reason}" for d in problems if d.kept
            )
        if self.counts:
            logger.warning(
                "helion_attention_swap: %s",
                ", ".join(f"{kind}={n}" for kind, n in sorted(self.counts.items())),
            )
        if not lines:
            return
        message = "helion_attention_swap: " + "\n".join(lines)
        if self.strict:
            raise RuntimeError(f"{message}\n(the strict mode is on)")
        logger.warning(message)

    def _report_scratch(self) -> None:
        """Log, at INFO level, the BF16 scratch of the global layers' packed
        storage on the plan, which holds the whole pool: every history runs on
        the plan (a pool too large for it keeps ``sdpa_varlen``, by design)."""
        for (name, rows, nbytes), n in self._scratches.items():
            decision = (
                f"{name}: a BF16 scratch of {rows} rows ({nbytes >> 20} MiB of K + V) "
                f"holds the pool of {rows} rows: every history runs on the plan"
            )
            logger.info(
                "helion_attention_swap: %d global packed-KV calls: %s",
                n,
                decision,
            )


class FinishHelionPrefillAttentionPass:
    """The pass after ``LowerOffGraphKVPass`` that finishes its
    ``HelionPrefillAttention``'s calls (``HelionPrefillAttention.finish``)."""

    requires_exported_program = True

    def __init__(self, attention: HelionPrefillAttention) -> None:
        self.attention = attention

    def __call__(self, exported_program: Any) -> Any:
        return self.attention.finish(exported_program)
