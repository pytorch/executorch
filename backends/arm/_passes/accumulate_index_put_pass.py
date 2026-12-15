# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import math
from typing import Sequence, Set, Type

import torch

from executorch.backends.arm._passes import ArmOpTargetedPass
from executorch.backends.arm._passes.arm_pass_utils import meta_without_qparams
from executorch.backends.arm._passes.decompose_index_tensor_to_gather_pass import (
    DecomposeIndexTensorToGatherPass,
)
from executorch.backends.arm._passes.rewrite_index_put_pass import RewriteIndexPutPass
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass

edge_ops = (exir_ops.edge.aten.index_put.default, exir_ops.edge.aten.index_put_.default)
aten_ops = (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default)

# Conservative allocation budget for this decomposition, not a target SRAM
# limit. Larger operations remain on the CPU.
MAX_ACCUMULATED_INDEX_PUT_BUFFER_BYTES = 4 * 1024 * 1024


def get_static_index_put_update_count(
    index_shapes: Sequence[Sequence[int | torch.SymInt]],
) -> int | None:
    """Return the broadcast update count, or None for symbolic index shapes."""
    if not index_shapes or any(
        isinstance(dim, torch.SymInt) for shape in index_shapes for dim in shape
    ):
        return None
    return math.prod(torch.broadcast_shapes(*index_shapes))


def get_accumulated_index_put_buffer_bytes(
    source: torch.Tensor, index_shapes: Sequence[Sequence[int | torch.SymInt]]
) -> int | None:
    """Estimate batched lowering allocations, or None for symbolic shapes.

    Count copies conservatively, including ones later passes may eliminate. This
    is an allocation estimate, not a target-specific peak-memory model.

    """
    num_updates = get_static_index_put_update_count(index_shapes)
    if num_updates is None:
        return None
    if num_updates <= 1:
        return 0
    if any(isinstance(dim, torch.SymInt) for dim in source.shape):
        return None

    # Zeros/destination/scatter/output copies, four value expansion/view
    # copies, and the widened reduction input: nine source-sized batches.
    # Six source-sized buffers cover reduction, addition, rescaling and copy.
    data_bytes = (9 * num_updates + 6) * source.numel() * max(source.element_size(), 4)

    # Each original index may be expanded, flattened, multiplied by its
    # stride, added and cast. The batch index needs arange/multiply/view/cast
    # storage too. Use INT64 sizes before narrowing and include stride scalars.
    index_bytes = 8 * (
        num_updates * (5 * len(index_shapes) + 4) + len(index_shapes) + 1
    )
    return data_bytes + index_bytes


def can_decompose_accumulated_index_put(
    source: torch.Tensor, index_shapes: Sequence[Sequence[int | torch.SymInt]]
) -> bool:
    """Check that static lowering allocations fit the decomposition budget."""
    buffer_bytes = get_accumulated_index_put_buffer_bytes(source, index_shapes)
    return (
        buffer_bytes is not None
        and buffer_bytes <= MAX_ACCUMULATED_INDEX_PUT_BUFFER_BYTES
    )


class AccumulateIndexPutPass(ArmOpTargetedPass):
    """Accumulate repeated indices by scattering into separate update batches.

    Each batch writes one update into zeros, then a reduction combines the
    batches before adding the source once. This changes floating-point addition
    order. A static allocation budget keeps larger cases on the CPU.

    """

    _passes_required_after: Set[Type[ExportPass]] = {
        DecomposeIndexTensorToGatherPass,
        RewriteIndexPutPass,
    }
    target_ops = aten_ops + edge_ops
    check_allowed_to_transform = True

    def call_operator(self, op, args, kwargs, meta):
        if op not in self.target_ops or not self.allowed_to_transform(meta):
            return super().call_operator(op, args, kwargs, meta)

        source, indices, values = args[:3]
        accumulate = args[-1] if len(args) == 4 else False

        if not accumulate:
            return super().call_operator(op, args, kwargs, meta)

        if any(index is None or index.data.dtype == torch.bool for index in indices):
            return super().call_operator(op, args, kwargs, meta)

        index_shapes = [index.data.shape for index in indices]
        if not can_decompose_accumulated_index_put(source.data, index_shapes):
            return super().call_operator(op, args, kwargs, meta)

        if meta.data.get("input_qparams") or meta.data.get("output_qparams"):
            raise RuntimeError(
                "Quantized accumulated index_put must be decomposed before "
                "quantization annotation."
            )

        ops = exir_ops.edge.aten if op in edge_ops else torch.ops.aten
        num_updates = get_static_index_put_update_count(index_shapes)
        assert num_updates is not None
        index_shape = torch.broadcast_shapes(*(index.data.shape for index in indices))
        if num_updates == 0:
            return source

        if num_updates == 1:
            gathered = super().call_operator(
                ops.index.Tensor, (source, indices), {}, meta
            )
            added_values = super().call_operator(
                ops.add.Tensor, (gathered, values), {}, meta
            )
            return super().call_operator(
                op, (source, indices, added_values), kwargs, meta
            )

        plain_meta = meta_without_qparams(meta)
        batch_indices = super().call_operator(
            ops.arange.start_step,
            (0, num_updates, 1),
            {"dtype": indices[0].data.dtype, "device": source.data.device},
            plain_meta,
        )
        flat_indices = [batch_indices]
        for index in indices:
            expanded = super().call_operator(
                ops.expand_copy.default, (index, index_shape), {}, plain_meta
            )
            flat_indices.append(
                super().call_operator(
                    ops.view_copy.default, (expanded, (num_updates,)), {}, plain_meta
                )
            )

        trailing_shape = source.data.shape[len(indices) :]
        expanded_values = super().call_operator(
            ops.expand_copy.default, (values, (*index_shape, *trailing_shape)), {}, meta
        )
        flat_values = super().call_operator(
            ops.view_copy.default,
            (expanded_values, (num_updates, *trailing_shape)),
            {},
            meta,
        )
        zeros = super().call_operator(
            ops.full.default,
            ((num_updates, *source.data.shape), 0),
            {"dtype": source.data.dtype, "device": source.data.device},
            meta,
        )
        scattered = super().call_operator(
            ops.index_put.default, (zeros, flat_indices, flat_values), {}, meta
        )
        delta = super().call_operator(
            ops.sum.dim_IntList,
            (scattered, [0]),
            {"dtype": source.data.dtype},
            meta,
        )
        result = super().call_operator(ops.add.Tensor, (source, delta), {}, meta)
        if op in (
            torch.ops.aten.index_put_.default,
            exir_ops.edge.aten.index_put_.default,
        ):
            result = super().call_operator(
                ops.copy_.default, (source, result), {}, meta
            )
        return result
