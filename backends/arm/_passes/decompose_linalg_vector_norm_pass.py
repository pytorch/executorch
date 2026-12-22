# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Set, Type

import torch
from executorch.backends.arm._passes import ArmOpTargetedPass
from executorch.backends.arm._passes.decompose_sqrt_pass import DecomposeSqrtPass
from executorch.backends.arm._passes.decompose_sum_pass import DecomposeSumPass
from executorch.backends.arm.tosa.specification import get_context_spec
from executorch.exir.pass_base import ExportPass


class DecomposeLinalgVectorNormPass(ArmOpTargetedPass):
    """Decompose L1 and L2 vector norms before quantization annotation.

    Edge legalization normally decomposes the norm later. Cast to the requested
    dtype before the first operation so intermediate results use that precision.

    """

    _passes_required_after: Set[Type[ExportPass]] = {
        DecomposeSqrtPass,
        DecomposeSumPass,
    }

    torch_linalg_vector_norm = (torch.ops.aten.linalg_vector_norm.default,)
    target_ops = torch_linalg_vector_norm
    check_allowed_to_transform = True

    def call_operator(self, op, args, kwargs, meta):
        if op not in self.target_ops or not self.allowed_to_transform(meta):
            return super().call_operator(op, args, kwargs, meta)

        # Extract inputs and optional arguments.
        # Expected args:
        #   args[0]: input tensor
        #   args[1]: norm order 'p' (optional, default: 2.0)
        #   args[2]: dimensions to reduce (should be provided)
        #   args[3]: keepdim flag (optional, default: False)
        input_tensor = args[0]
        norm_order = args[1] if len(args) > 1 else 2.0
        norm_dim = args[2] if len(args) > 2 else None
        keepdim = args[3] if len(args) > 3 else False
        dtype = kwargs.get("dtype")

        if norm_order not in (1, 2):
            raise ValueError(
                f"The order of {norm_order}\n"
                f"is not supported for linalg_vector_norm operator"
            )

        if dtype is not None:
            if dtype not in (torch.float16, torch.float32) and not (
                dtype == torch.bfloat16 and get_context_spec().support_extension("bf16")
            ):
                raise ValueError(
                    f"Unsupported dtype {dtype} for TOSA linalg_vector_norm"
                )
            if dtype != input_tensor.data.dtype:
                input_tensor = super().call_operator(
                    torch.ops.aten.to.dtype,
                    (input_tensor, dtype),
                    {},
                    meta,
                    updated=True,
                )

        # Sum over all dimensions if dim is None
        if norm_dim is None:
            rank = input_tensor.data.dim()
            dims = list(range(rank))
        else:
            dims = [norm_dim] if isinstance(norm_dim, int) else list(norm_dim)

        # Decomposition based on norm order.
        if norm_order == 1:
            op1 = super().call_operator(
                torch.ops.aten.abs.default, (input_tensor,), {}, meta
            )
            op2 = super().call_operator(
                torch.ops.aten.sum.dim_IntList, (op1, dims, keepdim), {}, meta
            )
            return op2

        elif norm_order == 2:
            # For p == 2, decomposition is sqrt(sum(x * x, dims, keepdim))
            op1 = super().call_operator(
                torch.ops.aten.mul.Tensor, (input_tensor, input_tensor), {}, meta
            )
            op2 = super().call_operator(
                torch.ops.aten.sum.dim_IntList, (op1, dims, keepdim), {}, meta
            )
            op3 = super().call_operator(torch.ops.aten.sqrt.default, (op2,), {}, meta)
            return op3
