# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Triton Top-K Kernel for ExecuTorch CUDA Backend.

Replaces aten.topk with a Triton implementation so the op is compiled
directly into the AOTInductor .so (no C++ fallback shim needed).

One program loads each row into a single thread block. Sorted output uses
K searches or a sort. Unsorted float32 output uses the CUDA radix cutoff
and preserves ATen's gather order.
"""

import torch
import triton
import triton.language as tl
from executorch.backends.cuda.triton.routing import (
    Candidate,
    REGULAR_LOWERING,
    regular_only,
    ReplacementPlan,
)
from torch.fx import Node
from torch.library import triton_op, wrap_triton


# A row must fit in one Triton thread block.
MAX_TOPK_WIDTH = 4096


def _next_power_of_2(x: int) -> int:
    """Return the smallest power of 2 >= x."""
    n = 1
    while n < x:
        n *= 2
    return n


@triton.jit
def _topk_kernel(
    X,
    OUT_V,
    OUT_I,
    stride_xn,
    stride_ovn,
    stride_oin,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    LARGEST: tl.constexpr,
):
    """Single-block topk: one program per row."""
    pid = tl.program_id(0).to(tl.int64)
    row_ptr = X + pid * stride_xn
    lanes = tl.arange(0, BLOCK)
    valid = lanes < N
    vals = tl.load(row_ptr + lanes, mask=valid, other=0)

    WIDE: tl.constexpr = X.dtype.element_ty.primitive_bitwidth == 64
    INT: tl.constexpr = tl.int64 if WIDE else tl.int32
    LAST: tl.constexpr = 2**63 - 1 if WIDE else 2**31 - 1
    order = vals
    if X.dtype.element_ty != INT:
        vals = vals.to(tl.float64 if WIDE else tl.float32)
        # Integers in the order of the values: minus the magnitude below 0, so -0 is
        # equal to 0, and NaN above infinity, whatever its sign, as on the CPU.
        bits = vals.to(INT, bitcast=True)
        sign = bits >> (63 if WIDE else 31)
        order = (bits ^ (sign & LAST)) - sign
        order = tl.where(vals != vals, LAST, order)
    order = ~order if LARGEST else order

    TOP_BLOCK: tl.constexpr = triton.next_power_of_2(K)
    slots = tl.arange(0, TOP_BLOCK)
    if WIDE:
        # No room for the index in a key: find each value, then its first free lane.
        index = tl.zeros([TOP_BLOCK], dtype=tl.int64)
        free = tl.where(valid, lanes, BLOCK)
        for slot in range(0, K):
            best = tl.min(tl.where(free < BLOCK, order, LAST), axis=0)
            lane = tl.min(tl.where(order == best, free, BLOCK), axis=0)
            index = tl.where(slots == slot, lane, index)
            free = tl.where(free == lane, BLOCK, free)
    else:
        padding: tl.constexpr = 2**63 - 1
        # The valid keys differ, and the smallest is the best.
        keys = tl.where(valid, (order.to(tl.int64) << 32) | lanes, padding)
        # With many rows, K searches are faster than a sort when K is small for the row
        # width (measured on an A100). Triton 3.8 cannot compile tl.topk for K = 1.
        if K == 1 or 2 * K * K < BLOCK:
            key = tl.min(keys, axis=0)
            best = tl.full([TOP_BLOCK], key, tl.int64)
            for slot in range(1, K):
                key = tl.min(tl.where(keys > key, keys, padding), axis=0)
                best = tl.where(slots == slot, key, best)
        else:
            best = tl.topk(keys, TOP_BLOCK, descending=False)
        index = best & 0xFFFFFFFF
    # A key has the order of a value, not its bits (-0, NaN).
    top = tl.load(row_ptr + index, mask=slots < K)
    tl.store(OUT_V + pid * stride_ovn + slots, top, mask=slots < K)
    tl.store(OUT_I + pid * stride_oin + slots, index, mask=slots < K)


@triton.jit
def _unsorted_f32_topk_kernel(
    X,
    OUT_V,
    OUT_I,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    TOP_BLOCK: tl.constexpr,
    LARGEST: tl.constexpr,
):
    # ATen's CUDA radix top-k gathers strict winners in input order, then
    # fills the remaining slots with the first elements equal to the cutoff.
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    valid = lanes < N
    values = tl.load(X + row * N + lanes, mask=valid, other=0.0)
    bits = values.to(tl.uint32, bitcast=True)
    # TopKTypeConfig<float> orders -0 below +0 and gives all NaNs the largest rank.
    ranks = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000)
    ranks = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0xFFFFFFFF, ranks)
    padding: tl.constexpr = 0 if LARGEST else 0xFFFFFFFF
    padded = tl.where(valid, ranks, padding)
    if K == 1:
        cutoff = tl.max(padded, axis=0) if LARGEST else tl.min(padded, axis=0)
    else:
        best = tl.topk(padded, TOP_BLOCK, descending=LARGEST)
        cutoff = tl.sum(tl.where(tl.arange(0, TOP_BLOCK) == K - 1, best, 0), axis=0)
    better = valid & ((ranks > cutoff) if LARGEST else (ranks < cutoff))
    equal = valid & (ranks == cutoff)
    strict_pos = tl.cumsum(better.to(tl.int32), axis=0) - 1
    equal_pos = (
        tl.sum(better.to(tl.int32), axis=0) + tl.cumsum(equal.to(tl.int32), axis=0) - 1
    )
    position = tl.where(better, strict_pos, equal_pos)
    write = (better | equal) & (position < K)
    tl.store(OUT_V + row * K + position, values, mask=write)
    tl.store(OUT_I + row * K + position, lanes, mask=write)


@triton_op("triton::topk", mutates_args={})
def topk(
    self: torch.Tensor,
    k: int,
    dim: int = -1,
    largest: bool = True,
    sorted: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Triton top-k implementation.

    Supports arbitrary dim by transposing so the target dimension is last,
    running the kernel, then transposing back.

    Args:
        self: Input tensor on CUDA.
        k: Number of top elements.
        dim: Dimension to operate on (default -1).
        largest: If True return largest, else smallest.
        sorted: If True, order by value. Unsorted float32 follows CUDA's gather order.
            NaN is the largest. Sorted: -0 equals 0, and equal values keep their order.
            Unsorted float32: -0 is below 0.

    Returns:
        (values, indices) tensors with the topk dimension replaced by k.
    """
    # Normalize dim
    ndim = self.dim()
    if dim < 0:
        dim = dim + ndim

    N = self.shape[dim]
    if k < 0:
        raise ValueError(f"k ({k}) must be non-negative")
    if k > N:
        raise ValueError(f"k ({k}) is too big for dimension {dim} of size {N}")
    if N > MAX_TOPK_WIDTH:
        raise ValueError(
            f"N={N} exceeds max supported size {MAX_TOPK_WIDTH}. "
            "The kernel loads entire rows into one thread block."
        )

    # Handle empty dimension
    if N == 0:
        out_shape = list(self.shape)
        out_shape[dim] = 0
        values = self.new_empty(out_shape)
        indices = self.new_empty(out_shape, dtype=torch.int64)
        return values, indices

    # Move target dim to last position for contiguous row access
    if dim != ndim - 1:
        self = self.transpose(dim, ndim - 1).contiguous()
    elif not self.is_contiguous():
        self = self.contiguous()

    # Flatten all batch dims into one
    orig_shape = self.shape
    N = orig_shape[-1]  # row length
    num_rows = self.numel() // N
    x_flat = self.reshape(num_rows, N)

    # Allocate outputs
    values = torch.empty(num_rows, k, dtype=self.dtype, device=self.device)
    indices = torch.empty(num_rows, k, dtype=torch.int64, device=self.device)

    if k == 0 or num_rows == 0:
        # Reshape and transpose back
        out_shape = list(orig_shape)
        out_shape[-1] = k
        values = values.reshape(out_shape)
        indices = indices.reshape(out_shape)
        if dim != ndim - 1:
            values = values.transpose(dim, ndim - 1).contiguous()
            indices = indices.transpose(dim, ndim - 1).contiguous()
        return values, indices

    BLOCK = _next_power_of_2(N)

    grid = (num_rows,)
    if not sorted and self.dtype == torch.float32:
        wrap_triton(_unsorted_f32_topk_kernel)[grid](
            x_flat,
            values,
            indices,
            N=N,
            K=k,
            BLOCK=BLOCK,
            TOP_BLOCK=_next_power_of_2(k),
            LARGEST=largest,
        )
    else:
        wrap_triton(_topk_kernel)[grid](
            x_flat,
            values,
            indices,
            x_flat.stride(0),
            values.stride(0),
            indices.stride(0),
            N=N,
            K=k,
            BLOCK=BLOCK,
            LARGEST=largest,
        )

    # Reshape back to original batch shape with k replacing dim size
    out_shape = list(orig_shape)
    out_shape[-1] = k
    values = values.reshape(out_shape)
    indices = indices.reshape(out_shape)

    # Transpose back if we moved dim
    if dim != ndim - 1:
        values = values.transpose(dim, ndim - 1).contiguous()
        indices = indices.transpose(dim, ndim - 1).contiguous()

    return values, indices


@topk.register_fake
def _topk_abstract(
    self: torch.Tensor,
    k: int,
    dim: int = -1,
    largest: bool = True,
    sorted: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Abstract/fake implementation for torch.export."""
    ndim = self.dim()
    if dim < 0:
        dim = dim + ndim
    out_shape = list(self.shape)
    out_shape[dim] = k
    values = self.new_empty(out_shape)
    indices = self.new_empty(out_shape, dtype=torch.int64)
    return values, indices


def plan(node: Node) -> ReplacementPlan:
    """The replacement pass's preflight for ``topk``: the Triton kernel for
    rows of at most ``MAX_TOPK_WIDTH`` elements."""
    input_shape = node.args[0].meta["val"].shape
    dim = node.args[2] if len(node.args) > 2 else -1
    N = input_shape[dim]
    if N > MAX_TOPK_WIDTH:
        return regular_only("topk", f"N={N} > {MAX_TOPK_WIDTH}")
    return ReplacementPlan(
        "topk",
        (
            Candidate(REGULAR_LOWERING),
            Candidate(
                "topk",
                None,
                "topk",
                torch.ops.triton.topk,
                node.args,
                dict(node.kwargs),
            ),
        ),
        "topk",
        signature=f"topk({node.name})",
    )
