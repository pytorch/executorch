# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import json
from typing import Any, Callable, NamedTuple

import torch
from executorch.backends.cuda.triton.kernels import triton_mutation_cache
from executorch.backends.cuda.triton.kernels.nvfp4_kv import nvfp4_kv_store
from executorch.backends.cuda.triton.kernels.quant_kv import (
    kv_format_id,
    kv_format_spec,
    KV_FORMATS,
    Q4_GS32_ZPF16_KV_NORM_MAX_HEAD_DIM,
    q4_gs32_zpf16_kv_store,
)

# Imported for its registration side effect: the decomposition calls
# torch.ops.triton.sdpa, which only exists once this module has been loaded.
from executorch.backends.cuda.triton.kernels.sdpa import sdpa  # noqa: F401
from executorch.backends.cuda.triton.kernels.sdpa_varlen import (  # noqa: F401
    sdpa_varlen,
)
from executorch.backends.cuda.triton.kernels.seq_info import SEQ_INFO_WIDTH
from executorch.backends.transforms.utils import create_constant_placeholder
from executorch.exir.dialects._ops import ops as exir_ops
from torch._guards import detect_fake_mode
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind
from torch.fx.experimental.proxy_tensor import make_fx

OFFGRAPH_KV_COMPILE_SPEC = "offgraph_kv_manifest"
# Consumed by the runtime, not by this pass: "input_index:dim" naming
# the input whose extent is the number of tokens a step writes.
OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC = "offgraph_kv_step_width"
OFFGRAPH_KV_FQN_PREFIX = "__et_offgraph_kv_"

# Cell layout: every sequence of a batch shares one pool of per-token cells,
# and the runtime cache writes the step's placement and visibility into these
# buffers before each forward. Each is declared once per program at a fixed
# shape, so the runtime binds it at a fixed address that a captured CUDA graph
# may keep.
OFFGRAPH_KV_CELLS_FQN = OFFGRAPH_KV_FQN_PREFIX + "cells"
OFFGRAPH_KV_READ_LEN_FQN = OFFGRAPH_KV_FQN_PREFIX + "read_len"


# Batched-sequence layout: each sequence keeps its own column of every layer's
# storage, and the runtime cache writes which column each token belongs to
# (seq_cols) and each run of one sequence's query rows (seq_info) before each
# forward. Declared once per program at a fixed shape, like the cell buffers.
OFFGRAPH_KV_SEQ_COLS_FQN = OFFGRAPH_KV_FQN_PREFIX + "seq_cols"
OFFGRAPH_KV_SEQ_INFO_FQN = OFFGRAPH_KV_FQN_PREFIX + "seq_info"

# Layouts whose step packs tokens of several sequences on one axis.
PACKED_LAYOUTS = ("cell", "batched-sequence")

# What a layer's storage holds: BF16 K/V, or q4_gs32_zpf16 (quant_kv.py) or NVFP4
# (nvfp4_kv.py) packed rows, which only the batched-sequence layout writes and
# reads. Each layer names its own (the manifest's kv_dtype is the default). The
# pass only declares the storage; the exporter publishes
# write_offgraph_kv_formats(offgraph_kv_layer_dtypes(manifest))
# (extension/llm/export/model_metadata.py) so the runtime allocates the same
# rows.
KV_DTYPES = tuple(fmt.name for fmt in KV_FORMATS.values())


def batched_sequence_max_segments(max_seqs: int) -> int:
    """Rows of seq_info: one per run of a sequence's query rows in a step.

    Same rule as batched_sequence_max_segments() in
    backends/cuda/runtime/cuda_kv_cache.h, which checks steps against it.
    """
    return 2 * max_seqs


def offgraph_kv_mask_fqn(window: int) -> str:
    """The step mask shared by every layer of ``window`` (0 = full history)."""
    return f"{OFFGRAPH_KV_FQN_PREFIX}mask_w{window}"


def ring_physical_capacity(window: int, max_write: int) -> int:
    """Slots a ring layer needs to serve one step of up to ``max_write`` tokens.

    A step writes all its tokens before attending, and its earliest query still
    reads back to ``position - window + 1``, so ``window + max_write - 1``
    positions must be live at once. Sizing the ring to the window alone lets a
    step overwrite cells its own earlier queries still attend to.

    Matches ``RingPolicy`` in executorch/extension/llm/cache/sequence_cache.h;
    the CUDA runtime applies the same formula when it allocates.
    """
    if window <= 0:
        raise ValueError("ring cache requires a positive window")
    if max_write <= 0:
        raise ValueError("ring cache requires a positive max_write")
    return window + max_write - 1


def parse_offgraph_kv_manifest(value: bytes) -> dict[str, Any]:  # noqa: C901
    manifest = json.loads(value.decode("utf-8"))
    if manifest.get("version") != 1:
        raise ValueError("off-graph KV manifest version must be 1")
    maximum_capacity = manifest.get("maximum_capacity")
    if not isinstance(maximum_capacity, int) or maximum_capacity <= 0:
        raise ValueError("off-graph maximum_capacity must be positive")
    max_write = manifest.get("max_write")
    if not isinstance(max_write, int) or max_write <= 0:
        raise ValueError("off-graph max_write must be positive")
    layout = manifest.setdefault("layout", "sequence")
    if layout not in ("sequence", *PACKED_LAYOUTS):
        raise ValueError(f"invalid off-graph KV layout {layout!r}")
    kv_dtype = manifest.setdefault("kv_dtype", "bf16")
    if kv_dtype not in KV_DTYPES:
        raise ValueError(f"invalid off-graph KV dtype {kv_dtype!r}")
    if layout == "batched-sequence":
        for key in ("max_seqs", "max_segments"):
            if not isinstance(manifest.get(key), int) or manifest[key] <= 0:
                raise ValueError(f"off-graph batched-sequence layout needs {key} > 0")
        if manifest["max_segments"] != batched_sequence_max_segments(
            manifest["max_seqs"]
        ):
            raise ValueError(
                "off-graph batched-sequence max_segments must equal "
                "batched_sequence_max_segments(max_seqs)"
            )
        if not isinstance(manifest.setdefault("causal", True), bool):
            raise ValueError("off-graph causal must be a bool")
        if not isinstance(manifest.setdefault("context_window", False), bool):
            raise ValueError("off-graph context_window must be a bool")
        if manifest["context_window"] and manifest["causal"]:
            raise ValueError("off-graph context_window requires non-causal attention")
        if not isinstance(manifest.setdefault("symmetric_window", False), bool):
            raise ValueError("off-graph symmetric_window must be a bool")
        if manifest["symmetric_window"] and (
            manifest["causal"] or manifest["context_window"]
        ):
            raise ValueError(
                "off-graph symmetric_window requires non-causal per-query attention"
            )
    if layout == "cell":
        # A cell step packs tokens of several sequences into the shared pool,
        # so the pool bounds its width, not one sequence's capacity.
        max_cells = manifest.get("max_cells")
        if not isinstance(max_cells, int) or max_cells < max_write:
            raise ValueError("off-graph cell layout needs max_cells >= max_write")
    elif max_write > maximum_capacity:
        raise ValueError("off-graph max_write must be in [1, maximum_capacity]")
    layers = manifest.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("off-graph manifest must contain layers")
    by_id = {}
    for layer in layers:
        layer_id = layer.get("layer_id")
        policy = layer.get("policy")
        window = layer.get("window", 0)
        if not isinstance(layer_id, int) or layer_id < 0 or layer_id in by_id:
            raise ValueError("off-graph layer_id must be unique and nonnegative")
        if policy not in ("flat", "ring"):
            raise ValueError(f"invalid off-graph cache policy {policy!r}")
        if policy == "ring" and (not isinstance(window, int) or window <= 0):
            raise ValueError("off-graph ring cache requires a positive window")
        layer_dtype = layer.setdefault("kv_dtype", kv_dtype)
        if layer_dtype not in KV_DTYPES:
            raise ValueError(
                f"invalid off-graph KV dtype {layer_dtype!r} for layer {layer_id}"
            )
        if layer_dtype == "nvfp4" and layout != "batched-sequence":
            raise NotImplementedError(
                f"off-graph nvfp4 storage (layer {layer_id}) is implemented only "
                f"for the batched-sequence layout, not {layout!r}"
            )
        if layer_dtype != "bf16" and layout != "batched-sequence":
            raise ValueError(
                f"off-graph {layer_dtype} storage (layer {layer_id}) needs the "
                f"batched-sequence layout, not {layout!r}"
            )
        by_id[layer_id] = layer
    manifest["layers_by_id"] = by_id
    return manifest


def offgraph_kv_layer_dtypes(manifest: dict[str, Any]) -> list[str]:
    """Each layer's storage, indexed by layer_id as the runtime's layers are.

    ``manifest`` is parsed (``parse_offgraph_kv_manifest``); its layer ids must
    be dense from 0.
    """
    by_id = manifest["layers_by_id"]
    if sorted(by_id) != list(range(len(by_id))):
        raise ValueError(
            "off-graph layer ids must be 0..n-1 to publish per-layer storage"
        )
    return [by_id[layer_id]["kv_dtype"] for layer_id in range(len(by_id))]


def ring_attention_mask(
    position: torch.Tensor, buf_size: int, window: int
) -> torch.Tensor:
    """Bool (1, 1, T_q, buf_size) mask: which ring slots each query may read.

    A ring's live region wraps rather than being a prefix, so ``kv_len`` cannot
    *tighten* the sweep once the ring has wrapped; every slot is swept and this
    says which ones count. ``ring_pos`` recovers the logical position a slot
    currently holds -- slots at or before the newest write belong to the current
    lap, later ones to the previous one -- and the rest is ordinary causal plus
    sliding-window on those positions. Sweeping the whole ring is bounded work:
    ``buf_size`` is a constant.

    Note the ``ring_pos >= 0`` term: before the ring wraps it marks every slot
    at or past ``total_written`` dead, which is what lets ``offgraph_step`` pass
    that same bound to sdpa without dropping a live slot.

    Same rule as ``_build_masks`` in the in-graph model
    (examples/models/muse-glimmer/model/model.py); only ``buf_size`` differs,
    since off-graph sizes the ring by ring_physical_capacity() rather than
    twice the window.
    """
    position = position.reshape(-1)
    total_written = position[-1] + 1
    j = torch.arange(buf_size, dtype=position.dtype, device=position.device)
    ring_pos = j + ((total_written - 1 - j) // buf_size) * buf_size
    delta = position.unsqueeze(1) - ring_pos.unsqueeze(0)
    live = (ring_pos >= 0) & (delta >= 0) & (delta < window)
    return live.unsqueeze(0).unsqueeze(0)


def _write(storage: torch.Tensor, slots: torch.Tensor, kv: torch.Tensor) -> None:
    # Index the contiguous BSHD buffer directly. Writing through a BHSD
    # transpose of it makes Inductor copy the whole declared buffer out and
    # back every step, which also reaches past what the runtime allocated.
    storage.index_copy_(1, slots, kv.transpose(1, 2))


def offgraph_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    position: torch.Tensor,
    k_storage: torch.Tensor,
    v_storage: torch.Tensor,
    scale: float,
    buf_size: int,
    mask: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Write this step's K/V into their slots, then attend.

    One step for both policies. A flat layer is a ring that never wraps: its
    ``buf_size`` is the full capacity, so ``position % buf_size`` is the
    position, and it passes no mask, so sdpa applies bottom-right causal from
    ``kv_len`` on device without materializing one. A ring layer passes the
    ``ring_attention_mask`` every ring layer of the step shares.

    ``k``/``v`` are BHSD; the storage is BSHD (see ``LowerOffGraphKVPass``).
    sdpa returns the query's dtype; ``out_dtype`` is the neutral op's requested
    output dtype.
    """
    position = position.reshape(-1)
    slots = position % buf_size
    _write(k_storage, slots, k)
    _write(v_storage, slots, v)
    # A GPU scalar, so the bound still tracks the sequence under CUDA-graph
    # replay while shapes stay static. It is also safe on a ring: before the
    # ring wraps, ring_attention_mask marks every slot at or past
    # ``total_written`` dead via its ``ring_pos >= 0`` guard, and once it wraps
    # sdpa clamps the bound to the buffer, restoring the full sweep. Without it
    # the call misses sdpa's decode split-K dispatch.
    #
    # Positions are contiguous, so this equals position[-1] + 1 at runtime. It
    # is written with the step width from the shape because AOTI autotunes sdpa
    # on generated inputs whose integer data is zero: a bound read entirely
    # from position data tunes as a one-token context and picks a tile that
    # runs long prefill markedly slower.
    kv_len = position[0] + position.shape[0]
    out = torch.ops.triton.sdpa(
        q,
        k_storage.transpose(1, 2),
        v_storage.transpose(1, 2),
        mask,
        0.0,
        mask is None,
        scale,
        True,
        kv_len,
    )
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out


def cell_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    cells: torch.Tensor,
    read_len: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Write this step's K/V into the cells the cache placed it in, then attend.

    Placement and visibility are decided on the host by the runtime cache,
    which writes them into ``cells``, ``mask`` and ``read_len`` before the
    forward: token i lands in cell ``cells[i]`` and attends cell j iff
    ``mask[0, 0, i, j]``. Cells of several sequences interleave in one pool,
    so no causal alignment describes visibility and the mask is always
    explicit. ``read_len`` bounds the sweep to the occupied extent.

    ``cells`` and ``mask`` are declared at the widest step; writes use the
    first K/V-width cells and attention uses the first query-width mask rows.
    ``k``/``v`` are BHSD; the pools are BSHD. sdpa returns
    the query's dtype; ``out_dtype`` is the neutral op's requested output dtype.
    """
    query_width = q.shape[2]
    slots = cells[: k.shape[2]]
    _write(k_pool, slots, k)
    _write(v_pool, slots, v)
    out = torch.ops.triton.sdpa(
        q,
        k_pool.transpose(1, 2),
        v_pool.transpose(1, 2),
        mask[:, :, :query_width, :],
        0.0,
        False,
        scale,
        True,
        read_len,
    )
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out


class PrefillAttention(NamedTuple):
    """The attention call ``batched_sequence_step`` makes over a layer's
    storage, as plain values: what a prefill-attention emitter
    (``LowerOffGraphKVPass``'s ``prefill_attention``) decides from. The
    storage views are ``[rows, columns, H, D]``; ``ring_rows`` is ``rows`` on
    a ring layer, else 0."""

    layer_id: int
    scale: float
    causal: bool
    window: int
    ring_rows: int
    rows: int
    columns: int
    context_window: bool
    symmetric_window: bool
    kv_dtype: str


# An emitter: ``(call, q, k, v, seq_info) -> out``, traced inside the
# decomposition in place of ``sdpa_varlen_attention``.
PrefillAttentionEmitter = Callable[
    [PrefillAttention, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]


def sdpa_varlen_attention(
    call: PrefillAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_info: torch.Tensor,
) -> torch.Tensor:
    """The batched-sequence step's attention: ``triton::sdpa_varlen`` over the
    storage views."""
    return torch.ops.triton.sdpa_varlen(
        q,
        k,
        v,
        seq_info,
        call.scale,
        call.causal,
        call.window,
        call.ring_rows,
        context_window=call.context_window,
        symmetric_window=call.symmetric_window,
        kv_format=kv_format_id(call.kv_dtype),
    )


def batched_sequence_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    position: torch.Tensor,
    k_storage: torch.Tensor,
    v_storage: torch.Tensor,
    seq_cols: torch.Tensor,
    seq_info: torch.Tensor,
    scale: float,
    rows: int,
    columns: int,
    window: int,
    ring: bool,
    causal: bool,
    out_dtype: torch.dtype | None = None,
    context_window: bool = False,
    symmetric_window: bool = False,
    kv_dtype: str = "bf16",
    k_norm_eps: float | None = None,
    inv_freq: torch.Tensor | None = None,
    attention: PrefillAttentionEmitter | None = None,
    layer_id: int = -1,
) -> torch.Tensor:
    """Write this step's K/V into each sequence's column, then attend.

    The storage is declared ``[1, rows * columns, H, D]``: row ``r`` of
    column ``c`` is slot ``r * pitch + c``, where ``pitch`` comes from
    ``seq_info[0, 4]``. It is ``[rows, pitch, H, D]``
    and grows by whole rows, as the sequence layout's does. Token ``i`` lands
    in column ``seq_cols[i]`` at row ``position % rows`` (a ring layer's rows
    wrap; a flat layer's never do). ``seq_info`` names each segment's query
    rows and length, so every query reads only its own column.

    ``seq_cols`` is declared at the widest step; writes use the first
    K/V-width entries. ``k``/``v`` are BHSD; the storage is BSHD.
    ``context_window`` gives every draft block query the same retained context
    before the block; ``symmetric_window`` uses strict per-query distance as in
    DFlash. Ordinary attention uses each query's own past-window bound.
    ``kv_dtype`` (``KV_DTYPES``) is what the storage holds: a q4_gs32_zpf16 storage row
    is a token-head's packed bytes, which ``q4_gs32_zpf16_kv_store`` writes, applying
    K's gainless RMS norm itself when given ``k_norm_eps``; an NVFP4 one those
    ``nvfp4_kv_store`` writes, applying K's norm and RoPE itself when given
    ``k_norm_eps`` / ``inv_freq``.
    Five-field ``seq_info`` supplies the physical pitch for writes and attention
    in every storage format; ``columns`` remains the declared maximum.
    ``attention`` (an emitter) computes the attention in place of
    ``sdpa_varlen_attention``, given the call's facts (``layer_id``'s).
    """
    position = position.reshape(-1)
    seq_cols = seq_cols[: k.shape[2]]
    if kv_dtype == "q4_gs32_zpf16":
        if inv_freq is not None:
            raise ValueError("the q4_gs32_zpf16 store does not apply RoPE")
        q4_gs32_zpf16_kv_store(
            k,
            v,
            position,
            k_storage,
            v_storage,
            seq_cols,
            rows,
            seq_info[0, 4:],
            k_norm_eps,
        )
    elif kv_dtype == "nvfp4":
        nvfp4_kv_store(
            k,
            v,
            position,
            k_storage,
            v_storage,
            rows,
            seq_info[0, 4:],
            seq_cols,
            inv_freq,
            k_norm_eps,
        )
    else:
        if k_norm_eps is not None:
            raise ValueError("BF16 storage does not apply K's RMS norm")
        pitch = seq_info[0, 4].to(torch.int64)
        slots = (position % rows) * pitch + seq_cols
        _write(k_storage, slots, k)
        _write(v_storage, slots, v)
    heads, width = k_storage.shape[2], k_storage.shape[3]
    call = PrefillAttention(
        layer_id,
        scale,
        causal,
        window,
        rows if ring else 0,
        rows,
        columns,
        context_window,
        symmetric_window,
        kv_dtype,
    )
    out = (attention or sdpa_varlen_attention)(
        call,
        q,
        k_storage.view(rows, columns, heads, width),
        v_storage.view(rows, columns, heads, width),
        seq_info,
    )
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out


def _batched_sequence_step_fn(
    scale: float,
    rows: int,
    columns: int,
    window: int,
    ring: bool,
    causal: bool,
    out_dtype,
    context_window: bool = False,
    symmetric_window: bool = False,
    kv_dtype: str = "bf16",
    prologue=None,
    attention: PrefillAttentionEmitter | None = None,
    layer_id: int = -1,
):
    def fn(q, k, v, position, k_storage, v_storage, seq_cols, seq_info, *inv_freq):
        k, v, k_norm_eps = _store_operands(prologue, k, v)
        return batched_sequence_step(
            q,
            k,
            v,
            position,
            k_storage,
            v_storage,
            seq_cols,
            seq_info,
            scale,
            rows,
            columns,
            window,
            ring,
            causal,
            out_dtype,
            context_window,
            symmetric_window,
            kv_dtype,
            k_norm_eps,
            *inv_freq,
            attention=attention,
            layer_id=layer_id,
        )

    return fn


def _cell_step_fn(scale: float, out_dtype):
    def fn(q, k, v, k_pool, v_pool, cells, read_len, mask):
        return cell_step(
            q, k, v, k_pool, v_pool, cells, read_len, mask, scale, out_dtype
        )

    return fn


def _mask_fn(buf_size: int, window: int):
    """Freeze the constants in a closure rather than as default arguments.

    ``make_fx`` builds the traced signature from ``co_argcount``, which counts
    defaulted parameters, so a function carrying its constants as defaults is
    judged under-supplied and the trace is rejected before it starts.
    """

    def fn(position):
        return ring_attention_mask(position, buf_size, window)

    return fn


def _step_fn(scale: float, buf_size: int, masked: bool, out_dtype):
    if masked:

        def fn(q, k, v, position, k_storage, v_storage, mask):
            return offgraph_step(
                q,
                k,
                v,
                position,
                k_storage,
                v_storage,
                scale,
                buf_size,
                mask,
                out_dtype,
            )

    else:

        def fn(q, k, v, position, k_storage, v_storage):
            return offgraph_step(
                q,
                k,
                v,
                position,
                k_storage,
                v_storage,
                scale,
                buf_size,
                out_dtype=out_dtype,
            )

    return fn


# Ops that pass a tensor's values through unchanged, which the export of a
# position input may place between the method input and the cache op.
_VALUE_PRESERVING_OPS = (
    "view",
    "reshape",
    "unsqueeze",
    "squeeze",
    "expand",
    "clone",
    "alias",
    "_to_copy",
)


def _source_input(node):
    while node.op == "call_function" and any(
        name in str(node.target) for name in _VALUE_PRESERVING_OPS
    ):
        node = node.args[0]
    return node


def _cell_position_source(node):
    # Edge conversion emits copy variants of the value-preserving view ops.
    # Match overloads exactly rather than admitting arbitrary name substrings.
    preserving = tuple(
        op
        for name in (
            *_VALUE_PRESERVING_OPS,
            "view_copy",
            "unsqueeze_copy",
            "squeeze_copy",
            "expand_copy",
            "alias_copy",
        )
        for op in (
            getattr(torch.ops.aten, name).default,
            getattr(exir_ops.edge.aten, name).default,
        )
    )
    selects = (
        torch.ops.aten.index_select.default,
        exir_ops.edge.aten.index_select.default,
    )
    width = node.meta["val"].shape[0]
    selected = False
    while node.op == "call_function":
        if node.target in preserving:
            node = node.args[0]
        elif node.target in selects and not selected:
            source, dim, index = node.args
            shape = source.meta["val"].shape
            if (
                dim != 0
                or shape[0] != width
                or tuple(node.meta["val"].shape) != tuple(shape)
                or index.meta["val"].dim() != 1
                or index.meta["val"].shape[0] != shape[0]
            ):
                raise ValueError(
                    "off-graph cell position index_select must preserve full width on dim 0"
                )
            selected = True
            node = source
        else:
            break
    return node


class _StorePrologue(NamedTuple):
    """K before its RMS norm (and, for NVFP4, its RoPE), and V, both
    [B, T, H_kv, D] graph values.

    The quantized store reads them in place of the neutral op's BHSD K/V and
    normalizes (and rotates) K itself, reproducing the BF16 K the graph would
    compute, so the step runs no separate kernels for them and its storage
    holds the bytes it would hold without the fusion.
    """

    k: torch.fx.Node
    v: torch.fx.Node
    k_norm_eps: float | None
    # (start, end, heads) when k / v is the [B, T, W] projection output whose
    # columns [start, end) are the operand: the step views them itself.
    k_cols: tuple[int, int, int] | None = None
    v_cols: tuple[int, int, int] | None = None
    # The [D/2] fp32 RoPE frequencies when K is rotated at the step's positions.
    inv_freq: torch.fx.Node | None = None


_SLICES = (exir_ops.edge.aten.slice.Tensor, exir_ops.edge.aten.slice_copy.Tensor)


def _call(node, *targets) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target in targets
    )


def _cast_source(node, dtype):
    """``x`` when ``node`` only casts ``x`` to ``dtype``."""
    if _call(node, exir_ops.edge.aten._to_copy.default):
        cast = node.kwargs == {"dtype": dtype}
    elif _call(node, exir_ops.edge.dim_order_ops._to_dim_order_copy.default):
        order = node.kwargs.get("dim_order")
        cast = (
            node.kwargs.keys() <= {"dtype", "dim_order"}
            and node.kwargs.get("dtype") == dtype
            and (order is None or list(order) == sorted(order))
        )
    else:
        return None
    return node.args[0] if cast else None


def _head_transpose_source(node):
    """``x`` [B, T, H, D] when ``node`` is its BHSD transpose."""
    edge = exir_ops.edge.aten
    if _call(node, edge.transpose_copy.int):
        dims = tuple(sorted(node.args[1:3]))
    elif _call(node, edge.permute_copy.default):
        dims = tuple(node.args[1])
    else:
        return None
    if node.meta["val"].dim() != 4 or dims not in ((1, 2), (0, 2, 1, 3)):
        return None
    return node.args[0]


def _gainless_rms_norm(node, head_dim: int):
    """``(x, eps)`` when ``node`` is ``F.rms_norm(x, (head_dim,), None, eps)``."""
    if not _call(node, exir_ops.edge.aten.rms_norm.default):
        return None
    x, shape, *rest = node.args
    weight = rest[0] if rest else node.kwargs.get("weight")
    eps = rest[1] if len(rest) > 1 else node.kwargs.get("eps")
    if list(shape) != [head_dim] or weight is not None or not isinstance(eps, float):
        return None
    return x, eps


def _projection_columns(node):
    """``(x, (start, end, heads))`` when ``node`` is columns [start, end) of
    a [B, T, W] ``x`` viewed as [B, T, heads, D], else ``(node, None)``.

    The edge program's ``view_copy`` of a column slice is a copy, which
    Inductor materializes for the store when the step width is dynamic; the
    same view taken inside the step is a view of the projection output."""
    if not _call(node, exir_ops.edge.aten.view_copy.default):
        return node, None
    sliced = node.args[0]
    if not _call(sliced, *_SLICES):
        return node, None
    x, dim, start, end, step = (
        *sliced.args,
        *(0, None, None, 1)[len(sliced.args) - 1 :],
    )
    shape = tuple(node.meta["val"].shape)
    base = x.meta["val"]
    if (
        base.dim() != 3
        or len(shape) != 4
        or shape[:2] != tuple(base.shape[:2])
        or dim not in (-1, 2)
        or step != 1
        or not (isinstance(start, int) and isinstance(end, int))
        or not 0 <= start < min(end, base.shape[2]) == start + shape[2] * shape[3]
    ):
        return node, None
    return x, (start, start + shape[2] * shape[3], shape[2])


def _angle_table(node, trig):
    """``(position, inv_freq)`` when ``node`` is
    ``trig(outer(position.float(), inv_freq))`` unsqueezed to [1, 1, T, D/2]."""
    table = node
    for _ in range(2):
        if not _call(table, exir_ops.edge.aten.unsqueeze_copy.default):
            return None
        table = table.args[0]
    if not _call(table, trig):
        return None
    if tuple(node.meta["val"].shape) != (1, 1, *table.meta["val"].shape):
        return None
    freqs = table.args[0]
    if not _call(freqs, exir_ops.edge.aten.outer.default):
        return None
    position = _cast_source(freqs.args[0], torch.float32)
    return None if position is None else (position, freqs.args[1])


def _rotation_terms(stack):
    """``(x1, x2, cos, sin)`` when ``stack`` interleaves
    ``x1 * cos - x2 * sin`` and ``x1 * sin + x2 * cos``."""
    if not _call(stack, exir_ops.edge.aten.stack.default):
        return None
    if stack.args[1:] not in ((-1,), (4,)) or len(stack.args[0]) != 2:
        return None
    even, odd = stack.args[0]
    if not (
        _call(even, exir_ops.edge.aten.sub.Tensor)
        and _call(odd, exir_ops.edge.aten.add.Tensor)
        and not even.kwargs
        and not odd.kwargs
    ):
        return None
    terms = []
    for mul in (*even.args, *odd.args):
        if not _call(mul, exir_ops.edge.aten.mul.Tensor):
            return None
        a, b = mul.args
        terms.append((a, b) if _call(a, *_SLICES) else (b, a))
    (x1, cos), (x2, sin) = terms[:2]
    if {terms[2], terms[3]} != {(x1, sin), (x2, cos)}:
        return None
    return x1, x2, cos, sin


def _interleaved_rope(node, head_dim: int):
    """``(x, position, inv_freq)`` when ``node`` is ``rotate_interleaved``
    (examples/models/muse-glimmer/model/model.py) of BHSD ``x`` in fp32 by
    the angles ``position * inv_freq``, cast back to ``x``'s dtype."""
    flat = _cast_source(node, node.meta["val"].dtype)
    if not _call(flat, exir_ops.edge.aten.view_copy.default):
        return None
    terms = _rotation_terms(flat.args[0])
    if terms is None:
        return None
    x1, x2, cos, sin = terms
    if not all(_call(x, *_SLICES) and len(x.args) == 5 for x in (x1, x2)):
        return None
    xc, dim, start, end, step = x1.args
    if x2.args[0] is not xc or list(x2.args[1:]) != [dim, 1, end, 2]:
        return None
    if dim not in (-1, 3) or end < head_dim or (start, step) != (0, 2):
        return None
    x = _cast_source(xc, torch.float32)
    tables = (
        _angle_table(cos, exir_ops.edge.aten.cos.default),
        _angle_table(sin, exir_ops.edge.aten.sin.default),
    )
    if x is None or None in tables or tables[0] != tables[1]:
        return None
    if x.meta["val"].dtype != node.meta["val"].dtype:
        return None
    position, inv_freq = tables[0]
    inv = inv_freq.meta["val"]
    # The store loads inv_freq as contiguous FP32.
    if (
        inv.dtype != torch.float32
        or tuple(inv.shape) != (head_dim // 2,)
        or not inv.is_contiguous()
    ):
        return None
    return x, position, inv_freq


def _store_prologue(node, rope: bool = False) -> _StorePrologue | None:
    """What a quantized store can take over from the graph around ``node``.

    Matches K as an attention layer computes it: an optional gainless RMS norm
    over [B, T, H, D] and the head transpose, then, with ``rope`` (the NVFP4
    store), an optional interleaved RoPE at the step's own positions; and V's
    head transpose. Anything else, a rotated K without ``rope`` included, keeps
    the neutral op's K/V. K's norm stays in the graph past the head dim the
    store's fused norm takes (``Q4_GS32_ZPF16_KV_NORM_MAX_HEAD_DIM``).
    """
    k, v, position = node.args[1:4]
    head_dim = k.meta["val"].shape[-1]
    inv_freq = None
    rotated = _interleaved_rope(k, head_dim) if rope else None
    if rotated is not None:
        k, rope_position, inv_freq = rotated
        if _source_input(rope_position) is not _source_input(position):
            return None
    k, v = _head_transpose_source(k), _head_transpose_source(v)
    if k is None or v is None:
        return None
    eps = None
    norm = (
        _gainless_rms_norm(k, head_dim)
        if head_dim <= Q4_GS32_ZPF16_KV_NORM_MAX_HEAD_DIM
        else None
    )
    if norm is not None:
        k, eps = norm
    k, k_cols = _projection_columns(k)
    v, v_cols = _projection_columns(v)
    return _StorePrologue(k, v, eps, k_cols, v_cols, inv_freq)


def _quantized_store_prologue(node, layer) -> _StorePrologue | None:
    """What the store of ``layer``'s storage takes over: K's norm and the head
    transposes for q4_gs32_zpf16, also K's RoPE for NVFP4; nothing for BF16."""
    if layer["kv_dtype"] == "bf16":
        return None
    if layer["kv_dtype"] == "nvfp4":
        return _store_prologue(node, rope=True)
    return _store_prologue(node)


def _qkv(node, prologue):
    """The step's q, k, v graph values: K/V a fused store reads, or the op's."""
    q, k, v = node.args[0:3]
    return (q, k, v) if prologue is None else (q, prologue.k, prologue.v)


def _rope_args(prologue):
    if prologue is None or prologue.inv_freq is None:
        return ()
    return (prologue.inv_freq,)


def _store_operands(prologue, k, v):
    """The step's K/V and K's norm eps: the BHSD views of a fused store's
    [B, T, H, D] operands, or the neutral op's own."""
    if prologue is None:
        return k, v, None
    k, v = (
        x if cols is None else x[..., cols[0] : cols[1]].unflatten(-1, (cols[2], -1))
        for x, cols in ((k, prologue.k_cols), (v, prologue.v_cols))
    )
    return k.transpose(1, 2), v.transpose(1, 2), prologue.k_norm_eps


class CheckOffGraphKVStepWidthPass:
    """Check the declared step width against the delegated program.

    The runtime reads each step's token count from input ``input`` at ``dim``
    of the delegate. That index is the delegate's own input order, which
    partitioning decides, so it is checked here, after partitioning: every
    cache op's position must come from that input, whose ``dim`` must be the
    position's length.
    """

    requires_exported_program = True

    def __init__(self, value: bytes, layout: str = "sequence") -> None:
        if layout not in ("sequence", *PACKED_LAYOUTS):
            raise ValueError(f"invalid off-graph KV layout {layout!r}")
        self._packed = layout in PACKED_LAYOUTS
        text = value.decode("utf-8")
        fields = text.split(":")
        if len(fields) != 2 or not all(f.isdigit() for f in fields):
            raise ValueError(
                f"{OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC} must be "
                f'"input_index:dim", got {text!r}'
            )
        self._input, self._dim = (int(f) for f in fields)

    def __call__(self, exported_program: ExportedProgram) -> ExportedProgram:
        graph = exported_program.graph_module.graph
        user_inputs = set(exported_program.graph_signature.user_inputs)
        inputs = [
            n for n in graph.nodes if n.op == "placeholder" and n.name in user_inputs
        ]
        target = exir_ops.edge.kvcache.update_and_attend.default
        for node in graph.nodes:
            if node.op != "call_function" or node.target != target:
                continue
            if self._input >= len(inputs):
                raise ValueError(
                    f"off-graph KV step width names input {self._input}, but "
                    f"the delegate takes {len(inputs)}"
                )
            declared = inputs[self._input]
            position = node.args[3]
            source = (
                _cell_position_source(position)
                if self._packed
                else _source_input(position)
            )
            if source is not declared:
                raise ValueError(
                    f"off-graph KV step width names input {self._input} "
                    f"({declared.name}), but the cache op's position comes "
                    f"from {source.name}"
                )
            shape = declared.meta["val"].shape
            width = position.meta["val"].shape[0]
            if self._dim >= len(shape) or shape[self._dim] != width:
                raise ValueError(
                    f"off-graph KV step width names dim {self._dim} of "
                    f"{declared.name} {tuple(shape)}, which is not the step's "
                    f"{width} positions"
                )
            k, v = (arg.meta["val"] for arg in node.args[1:3])
            if k.shape[2] != width or v.shape[2] != width:
                raise ValueError(
                    "off-graph KV step width requires matching K/V extent and "
                    f"positions, got {k.shape[2]}, {v.shape[2]} and {width}"
                )
        return exported_program


class LowerOffGraphKVPass:
    requires_exported_program = True

    def __init__(
        self,
        manifest: dict[str, Any],
        prefill_attention: PrefillAttentionEmitter | None = None,
    ) -> None:
        """``prefill_attention``: the emitter of the batched-sequence layout's
        attention calls (``batched_sequence_step``), or None for
        ``sdpa_varlen``."""
        self._manifest = manifest
        self._prefill_attention = prefill_attention
        self._masks: dict[tuple[str, int, int], Any] = {}
        self._cell_buffers: dict[str, Any] = {}

    @property
    def _cell_layout(self) -> bool:
        return self._manifest.get("layout", "sequence") == "cell"

    @property
    def _batched_sequence_layout(self) -> bool:
        return self._manifest.get("layout", "sequence") == "batched-sequence"

    @property
    def _columns(self) -> int:
        # One per sequence, and a scratch column static-width padding writes.
        return self._manifest["max_seqs"] + 1

    @staticmethod
    def _compile_storage(shape, dtype: torch.dtype, device):
        # AOTI needs the logical metadata, while the runtime supplies storage.
        # Nothing can run on it, so lowering must keep AOTI's compile-time
        # autotune (generated inputs) rather than the JIT pass on real constants.
        empty = torch.empty(0, dtype=dtype, device=device)
        strides = torch._prims_common.make_contiguous_strides_for(shape)
        return torch.ops.aten._reshape_alias(empty, shape, strides).detach()

    @staticmethod
    def _check_supported(node) -> None:
        """Reject valid neutral-op inputs this lowering does not implement.

        Both would otherwise fail inside the trace with a shape error that says
        nothing about why.
        """
        _, k, v, position = (n.meta["val"] for n in node.args[0:4])
        if v.shape[-1] != k.shape[-1]:
            raise ValueError(
                "off-graph KV lowering requires v_head_dim == head_dim, got "
                f"{v.shape[-1]} and {k.shape[-1]}"
            )
        if position.dim() not in (1, 2) or (
            position.dim() == 2 and position.shape[1] != 1
        ):
            raise ValueError(
                "off-graph KV lowering supports one position component per "
                f"token ([T] or [T, 1]), got {tuple(position.shape)}"
            )

    def _layer_capacity(self, layer: dict[str, Any]) -> int:
        if self._cell_layout:
            # A window bounds what a query sees, not where its token lives: a
            # cell layout keeps every layer's history in the one pool.
            return self._manifest["max_cells"]
        if layer["policy"] == "ring":
            rows = ring_physical_capacity(layer["window"], self._manifest["max_write"])
            if self._batched_sequence_layout:
                # A sequence never reaches past its capacity, so a ring that
                # large never wraps.
                rows = min(rows, self._manifest["maximum_capacity"])
            return rows
        return self._manifest["maximum_capacity"]

    def _storage_nodes(
        self, exported_program: ExportedProgram, node, layer: dict[str, Any]
    ):
        layer_id = layer["layer_id"]
        # Shape and dtype come from the step's own K, so the storage cannot
        # disagree with what gets written into it. The manifest only carries
        # what the tensors cannot say: how the layer retains history, and how
        # far it may grow.
        kv = node.args[1].meta["val"]  # BHSD
        if kv.dtype != torch.bfloat16:
            raise ValueError(
                f"off-graph KV cache currently requires bfloat16, got {kv.dtype}"
            )
        head_dim = kv.shape[3]
        dtype, row = kv.dtype, head_dim
        if layer["kv_dtype"] != "bf16":
            fmt = kv_format_spec(kv_format_id(layer["kv_dtype"]))
            if head_dim < fmt.min_head_dim or head_dim & (head_dim - 1):
                raise ValueError(
                    f"the {fmt.name} off-graph KV cache needs a power-of-two "
                    f"head_dim >= {fmt.min_head_dim}, got {head_dim}"
                )
            dtype, row = fmt.storage_dtype, fmt.row_width(head_dim)
        capacity = self._layer_capacity(layer)
        # Declared at the maximum capacity, sequence-major (BSHD). Every access
        # is bounded by kv_len along the sequence dim, and with the sequence
        # outermost no other stride depends on capacity, so the runtime may
        # back this with an allocation holding only the rows written so far
        # and grow it. A BHSD declaration would put head h at h * capacity,
        # past any smaller allocation.
        if self._batched_sequence_layout:
            # Rows outermost, so the runtime grows every column at once.
            capacity *= self._columns
        shape = (kv.shape[0], capacity, kv.shape[1], row)
        prefix = f"{OFFGRAPH_KV_FQN_PREFIX}layer_{layer_id}"
        names = (f"{prefix}_k", f"{prefix}_v")
        values = (
            self._compile_storage(shape, dtype, kv.device),
            self._compile_storage(shape, dtype, kv.device),
        )
        return [
            self._runtime_buffer(exported_program, name, value)
            for name, value in zip(names, values)
        ]

    @staticmethod
    def _runtime_buffer(exported_program: ExportedProgram, name: str, value):
        graph = exported_program.graph_module.graph
        with graph.inserting_before(next(iter(graph.nodes))):
            return create_constant_placeholder(
                exp_program=exported_program,
                graph=graph,
                name=name,
                kind=InputKind.BUFFER,
                data=value,
                persistent_buffer=False,
            )

    def _cell_buffer(self, exported_program, name: str, shape, dtype, device):
        """A step buffer of a packed layout, declared once per program.

        Unlike the pools these are small, so they carry real (zero) bytes at
        compile time: Inductor reads small constants while it compiles, and
        they stay runtime-owned regardless, since the weight collector never
        serializes a runtime-owned FQN.
        """
        node = self._cell_buffers.get(name)
        if node is None:
            node = self._runtime_buffer(
                exported_program, name, torch.zeros(shape, dtype=dtype, device=device)
            )
            self._cell_buffers[name] = node
        return node

    def _lower_cell(
        self, exported_program, node, layer, k_storage, v_storage, out_dtype
    ):
        max_write = self._manifest["max_write"]
        max_cells = self._manifest["max_cells"]
        device = node.args[1].meta["val"].device
        window = layer["window"] if layer["policy"] == "ring" else 0
        cells = self._cell_buffer(
            exported_program, OFFGRAPH_KV_CELLS_FQN, (max_write,), torch.int64, device
        )
        read_len = self._cell_buffer(
            exported_program, OFFGRAPH_KV_READ_LEN_FQN, (1,), torch.int64, device
        )
        mask = self._cell_buffer(
            exported_program,
            offgraph_kv_mask_fqn(window),
            (1, 1, max_write, max_cells),
            torch.bool,
            device,
        )
        call_args = (
            *node.args[0:3],  # q, k, v
            k_storage,
            v_storage,
            cells,
            read_len,
            mask,
        )
        example_args = tuple(n.meta["val"] for n in call_args)
        return _cell_step_fn(node.args[5], out_dtype), call_args, example_args

    def _lower_batched_sequence(
        self, exported_program, node, layer, k_storage, v_storage, out_dtype
    ):
        device = node.args[1].meta["val"].device
        seq_cols = self._cell_buffer(
            exported_program,
            OFFGRAPH_KV_SEQ_COLS_FQN,
            (self._manifest["max_write"],),
            torch.int64,
            device,
        )
        seq_info = self._cell_buffer(
            exported_program,
            OFFGRAPH_KV_SEQ_INFO_FQN,
            (self._manifest["max_segments"], SEQ_INFO_WIDTH),
            torch.int32,
            device,
        )
        prologue = _quantized_store_prologue(node, layer)
        call_args = (
            *_qkv(node, prologue),
            node.args[3],
            k_storage,
            v_storage,
            seq_cols,
            seq_info,
            *_rope_args(prologue),
        )
        example_args = tuple(n.meta["val"] for n in call_args)
        ring = layer["policy"] == "ring"
        fn = _batched_sequence_step_fn(
            node.args[5],
            self._layer_capacity(layer),
            self._columns,
            layer["window"] if ring else 0,
            ring,
            self._manifest["causal"],
            out_dtype,
            self._manifest.get("context_window", False),
            self._manifest.get("symmetric_window", False),
            layer["kv_dtype"],
            prologue,
            self._prefill_attention,
            node.args[4],
        )
        return fn, call_args, example_args

    def _ring_mask(self, graph, position, buf_size: int, window: int, before):
        """Emit the ring mask once and share it across layers that match.

        It depends only on ``position``, so it can be hoisted above the cache
        writes and reused; every ring layer of a given window wants the same
        tensor, and at prefill widths that tensor is large enough that building
        one per layer dominates the step.
        """
        key = (position.name, buf_size, window)
        cached = self._masks.get(key)
        if cached is not None:
            return cached
        mask = self._inline(
            graph,
            _mask_fn(buf_size, window),
            (position.meta["val"],),
            (position,),
            before,
        )
        self._masks[key] = mask
        return mask

    def _lower_sequence(self, graph, node, layer, k_storage, v_storage, out_dtype):
        inputs = list(node.args[0:4])  # q, k, v, position
        call_args = (*inputs, k_storage, v_storage)
        example_args = tuple(n.meta["val"] for n in call_args)
        buf_size = self._layer_capacity(layer)
        masked = layer["policy"] == "ring"
        if masked:
            mask = self._ring_mask(graph, inputs[3], buf_size, layer["window"], node)
            call_args = (*call_args, mask)
            example_args = (*example_args, mask.meta["val"])
        return (
            _step_fn(node.args[5], buf_size, masked, out_dtype),
            call_args,
            example_args,
        )

    @staticmethod
    def _inline(graph, fn, example_args, call_args, before, fake_mode=False):
        """Trace ``fn`` and splice its body in ahead of ``before``.

        The decomposition is written once, as ordinary tensor code, and the
        tests import the very same functions -- so a test cannot agree with a
        mask the pass does not actually emit. With ``fake_mode`` it is traced
        under its inputs' fake mode (a prefill-attention emitter's higher-order
        ops dispatch only to a mode), and the subgraphs it traces (a
        ``torch.cond``'s branches) become attributes of the graph's module.
        """
        mode = detect_fake_mode(example_args) if fake_mode else None
        with mode if mode is not None else contextlib.nullcontext():
            traced = make_fx(fn)(*example_args)
        env = dict(
            zip(
                [n for n in traced.graph.nodes if n.op == "placeholder"],
                call_args,
            )
        )
        result = None
        with graph.inserting_before(before):
            for traced_node in traced.graph.nodes:
                if traced_node.op == "placeholder":
                    continue
                if traced_node.op == "output":
                    result = torch.fx.map_arg(traced_node.args[0], env.get)
                    continue
                if traced_node.op == "get_attr":
                    owner = graph.owning_module
                    name, index = traced_node.target, 0
                    while hasattr(owner, name):
                        index += 1
                        name = f"{traced_node.target}_{index}"
                    owner.register_module(name, getattr(traced, traced_node.target))
                    env[traced_node] = graph.get_attr(name)
                    env[traced_node].meta = dict(traced_node.meta)
                    continue
                env[traced_node] = graph.node_copy(traced_node, lambda n: env[n])
        return result

    def __call__(self, exported_program: ExportedProgram) -> ExportedProgram:
        graph_module = exported_program.graph_module
        # Mask and buffer nodes belong to one graph; never carry them into
        # another.
        self._masks = {}
        self._cell_buffers = {}
        target = exir_ops.edge.kvcache.update_and_attend.default
        modified = False
        # Every quantized layer traces the same store kernel.
        with triton_mutation_cache.enabled():
            for node in list(graph_module.graph.nodes):
                if node.op != "call_function" or node.target != target:
                    continue
                layer_id = node.args[4]
                if not isinstance(layer_id, int):
                    raise ValueError("off-graph layer_id must be a graph constant")
                layer = self._manifest["layers_by_id"].get(layer_id)
                if layer is None:
                    raise ValueError(f"off-graph manifest has no layer {layer_id}")

                self._check_supported(node)
                out_dtype = (
                    node.args[6] if len(node.args) > 6 else node.kwargs.get("out_dtype")
                )
                k_storage, v_storage = self._storage_nodes(
                    exported_program, node, layer
                )
                if self._cell_layout:
                    fn, call_args, example_args = self._lower_cell(
                        exported_program, node, layer, k_storage, v_storage, out_dtype
                    )
                elif self._batched_sequence_layout:
                    fn, call_args, example_args = self._lower_batched_sequence(
                        exported_program, node, layer, k_storage, v_storage, out_dtype
                    )
                else:
                    fn, call_args, example_args = self._lower_sequence(
                        graph_module.graph, node, layer, k_storage, v_storage, out_dtype
                    )
                if layer["kv_dtype"] != "bf16":
                    # FX counts no Triton kernel call as a side effect, and
                    # unlifting the program eliminates dead code: trace the
                    # quantized store functionally, its result copied back into
                    # the storage, as an aten in-place op would be.
                    fn = torch.func.functionalize(fn, remove="mutations")

                new_node = self._inline(
                    graph_module.graph,
                    fn,
                    example_args,
                    call_args,
                    node,
                    self._prefill_attention is not None,
                )
                new_node.meta = node.meta.copy()
                node.replace_all_uses_with(new_node)
                # The signature names the replacement where it named the call
                # (a program output).
                exported_program.graph_signature.replace_all_uses(
                    node.name, new_node.name
                )
                graph_module.graph.erase_node(node)
                modified = True
        if modified:
            graph_module.graph.eliminate_dead_code()
            graph_module.recompile()
        return exported_program
