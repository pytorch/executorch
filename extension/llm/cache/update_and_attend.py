# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The neutral ``kvcache::update_and_attend`` custom op.

Functional to the tracer (``mutates_args=()``): the KV cache is *not* a graph
tensor but off-graph runtime state, reached through a process-global registry.
When the exported program is run eagerly, the real kernel dispatches to
the installed cache via ``layer_id``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, Optional

import torch

from executorch.extension.llm.cache.reference_cache import attend


class CacheRegistry:
    """Off-graph KV caches keyed by cache_key, with one active at a time."""

    def __init__(self) -> None:
        self._caches: Dict[str, object] = {}
        self._active: Optional[str] = None

    def install(self, cache_key: str, cache: object) -> None:
        self._caches[cache_key] = cache

    def uninstall(self, cache_key: str) -> None:
        self._caches.pop(cache_key, None)
        if self._active == cache_key:
            self._active = None

    @contextmanager
    def active(self, cache_key: str) -> Iterator[None]:
        """Select the active cache for the enclosed forward(s) (control channel)."""
        if cache_key not in self._caches:
            raise KeyError(f"no cache installed under key {cache_key!r}")
        prev = self._active
        self._active = cache_key
        try:
            yield
        finally:
            self._active = prev

    def current(self) -> object:
        if self._active is None:
            raise RuntimeError(
                "update_and_attend called with no active cache; "
                "install a cache and enter its active(...) scope"
            )
        return self._caches[self._active]


REGISTRY = CacheRegistry()


@torch.library.custom_op("kvcache::update_and_attend", mutates_args=())
def update_and_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    position: torch.Tensor,
    layer_id: int,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Append this step's k/v to the layer's cache, then attend q over history.

    This op and its cache API are experimental and may change without notice.

    Tensors are BHSD (batch, heads, seq, dim); GQA/MQA is handled natively
    (``H_q`` is a multiple of ``H_kv``). q/k are already RoPE-rotated.

    Args:
        q: ``[B, H_q, q_len, head_dim]`` -- queries for this step's tokens.
            ``q_len`` equals the step's token count ``T``, except under a
            DFlash cell cache (``dflash_block_size`` set), where q holds only
            the step's query rows, each owner's last block rows (its last row
            for a block size of 0), so ``q_len <= T``.
        k: ``[B, H_kv, T, head_dim]`` -- new keys; ``H_kv <= H_q`` (GQA),
            same ``head_dim`` as q.
        v: ``[B, H_kv, T, v_head_dim]`` -- new values; ``v_head_dim`` may
            differ from ``head_dim`` (e.g. MLA).
        position: ``[T, n_dims]`` int -- per-token positions for cache
            placement + masking; ``n_dims`` = position components per token (1
            for standard sequence positions).
        layer_id: which layer's cache to use (node constant).
        scale: attention softmax scale (node constant).
        out_dtype: output dtype, independent of KV storage precision (node
            constant).

    Returns:
        ``[B, H_q, q_len, v_head_dim]`` attention output, in ``out_dtype``.

    Raises:
        ValueError: q's rows differ from the query rows the cache answers. A
            cache whose class defines ``query_count`` is asked for the rows
            before anything is written, so a refused step leaves no K/V behind. The cache's
            ``abandon_step`` runs first, if it has one (see ``ReferenceCache``).
    """
    cache = REGISTRY.current()
    count = (
        cache.query_count(layer_id, position)
        if callable(getattr(type(cache), "query_count", None))
        else None
    )
    if count is not None:
        _refuse_unless_answered(cache, count, q)
    specs = cache.update_and_fetch(layer_id, k, v, position)
    _refuse_unless_answered(cache, sum(spec.q_len for spec in specs), q)
    outputs = []
    start = 0
    for spec in specs:
        end = start + spec.q_len
        outputs.append(attend(q[:, :, start:end, :], spec, scale, out_dtype))
        start = end
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)


def _refuse_unless_answered(cache: object, answered: int, q: torch.Tensor) -> None:
    if answered != q.shape[-2]:
        if hasattr(cache, "abandon_step"):
            cache.abandon_step()
        raise ValueError(f"the cache answered {answered} of {q.shape[-2]} query tokens")


@update_and_attend.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    position: torch.Tensor,
    layer_id: int,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=out_dtype)
