# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
from typing import Set, Type

import torch

from executorch.backends.arm._passes import ArmOpTargetedPass
from executorch.backends.arm._passes.accumulate_index_put_pass import (
    can_decompose_accumulated_index_put,
)
from executorch.backends.arm._passes.rewrite_index_put_pass import RewriteIndexPutPass
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass


class NormalizeIndexPutNoneIndicesPass(ArmOpTargetedPass):
    """Normalize index_put with None:s in the indices_tensor list by moving
    None-indexed dims to the channel dimensions (*C_j in RewriteIndexPutPass
    teminology) by permutating the destination and data tensors. A None-index
    corresponds to selecting the entire dim, which is equivalent with being a
    channel dimension.

    Example:
    out = index_put(destination, [None, idx1, None, idx2], data)
    becomes
    destination_permuted = permute(destination, destination_dim_order)
    data_front_padded = reshape(data, front_padded_data_shape)
    data_permuted = permute(data, data_dim_order)
    out_permuted = index_put(destination_permuted, [idx1, idx2], data_permuted)
    out = permute(out_permuted, inverse_destination_dim_order)

    Where the permutations of destination and data are decided by how the indexes move.

    Contiguous explicit dims are replaced in place by the broadcast index
    shape, so those data dimensions must move to the front. With separated
    explicit dims, the broadcast index dimensions are already at the front.
    This applies to both accumulated and overwrite updates.

    """

    _passes_required_after: Set[Type[ExportPass]] = {RewriteIndexPutPass}
    target_ops = (
        exir_ops.edge.aten.index_put.default,
        exir_ops.edge.aten.index_put_.default,
        torch.ops.aten.index_put.default,
        torch.ops.aten.index_put_.default,
    )
    check_allowed_to_transform = True

    def _get_data_dim_order(
        self,
        explicit_dims: list[int],
        destination_dim_order: list[int],
        index_rank: int,
    ) -> list[int]:
        """Return dim_order of data tensor."""

        normalized_non_index_dims = destination_dim_order[len(explicit_dims) :]
        if not explicit_dims:
            raise RuntimeError("Expected at least one non-None index tensor.")
        rank = len(normalized_non_index_dims) + index_rank
        first = explicit_dims[0]
        if explicit_dims == list(range(first, first + len(explicit_dims))):
            return [
                *range(first, first + index_rank),
                *range(first),
                *range(first + index_rank, rank),
            ]
        return list(range(rank))

    def call_operator(self, op, args, kwargs, meta, updated: bool | None = False):
        if op not in self.target_ops or not self.allowed_to_transform(meta):
            return super().call_operator(op, args, kwargs, meta)

        if op in (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default):
            permute_op = torch.ops.aten.permute_copy.default
            reshape_op = torch.ops.aten.view_copy.default
            copy_op = torch.ops.aten.copy_.default
        else:
            permute_op = exir_ops.edge.aten.permute_copy.default
            reshape_op = exir_ops.edge.aten.view_copy.default
            copy_op = exir_ops.edge.aten.copy_.default

        destination, indices_tensor_list, data = args[:3]
        original_destination = destination
        indices_tensor_list = list(indices_tensor_list)
        if not any(indices_tensor is None for indices_tensor in indices_tensor_list):
            return super().call_operator(op, args, kwargs, meta)

        explicit_indices = [index for index in indices_tensor_list if index is not None]
        accumulate = len(args) > 3 and args[3]
        if accumulate and (
            any(index.data.dtype == torch.bool for index in explicit_indices)
            or not can_decompose_accumulated_index_put(
                destination.data, [index.data.shape for index in explicit_indices]
            )
        ):
            return super().call_operator(op, args, kwargs, meta)

        destination_shape = destination.data.shape
        explicit_dims = [
            dim_idx
            for dim_idx, index_tensor in enumerate(indices_tensor_list)
            if index_tensor is not None
        ]

        none_dims = [
            dim_idx
            for dim_idx, index_tensor in enumerate(indices_tensor_list)
            if index_tensor is None
        ]
        trailing_dims = list(range(len(indices_tensor_list), len(destination_shape)))

        # Handle None indexing of destination tensor.
        destination_dim_order = explicit_dims + none_dims + trailing_dims
        needs_destination_permute = destination_dim_order != list(
            range(len(destination_shape))
        )
        if needs_destination_permute:
            destination = super().call_operator(
                permute_op,
                (destination, destination_dim_order),
                {},
                meta,
                updated=True,
            )

        # Handle None indexing of data tensor.
        data_dim_order = self._get_data_dim_order(
            explicit_dims=explicit_dims,
            destination_dim_order=destination_dim_order,
            index_rank=len(
                torch.broadcast_shapes(
                    *(index.data.shape for index in explicit_indices)
                )
            ),
        )
        needs_data_permute = data_dim_order != list(range(len(data_dim_order)))

        if needs_data_permute:
            data_shape = list(data.data.shape)
            aligned_rank = len(data_dim_order)
            if len(data_shape) < aligned_rank:
                # We add dims to data when we move none dims, front pad data with unit dims to match.
                padded_shape = [1] * (aligned_rank - len(data_shape)) + data_shape
                data = super().call_operator(
                    reshape_op, (data, padded_shape), {}, meta, updated=True
                )
            data = super().call_operator(
                permute_op, (data, data_dim_order), {}, meta, updated=True
            )

        # Call index_put op.
        explicit_indices_tensors = [
            indices_tensor_list[dim_idx] for dim_idx in explicit_dims
        ]
        normalized_args = (destination, explicit_indices_tensors, data, *args[3:])
        out = super().call_operator(op, normalized_args, kwargs, meta, updated=True)

        if not needs_destination_permute:
            return out

        # If needed, reverse permutation of destination tensor.
        inv_dim_order = [0] * len(destination_dim_order)
        for new_dim, original_dim in enumerate(destination_dim_order):
            inv_dim_order[original_dim] = new_dim

        out = super().call_operator(
            permute_op, (out, inv_dim_order), {}, meta, updated=True
        )
        if op in (
            torch.ops.aten.index_put_.default,
            exir_ops.edge.aten.index_put_.default,
        ):
            out = super().call_operator(
                copy_op, (original_destination, out), {}, meta, updated=True
            )
        return out
