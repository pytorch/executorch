# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
import torch
from executorch.backends.transforms.fused_quant.graph_utils import (
    get_qparams_flat,
    get_qparams_from_node,
    insert_op_with_source_meta,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.backends.transforms.utils import get_constant
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from torch import fx
from torch.export import ExportedProgram

_SPATIAL_DIMS: dict[EdgeOpOverload, tuple[int, int]] = {
    exir_ops.edge.fused_quant.upsample_nearest2d.default: (2, 3),
    exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default: (1, 2),
}


def _integer_factors(
    node: fx.Node, spatial_dims: tuple[int, int]
) -> Optional[tuple[int, int]]:
    inp = get_arg(node, "inp", fx.Node)
    in_shape = inp.meta["val"].shape
    out_shape = node.meta["val"].shape
    h_dim, w_dim = spatial_dims
    in_h, in_w = int(in_shape[h_dim]), int(in_shape[w_dim])
    out_h, out_w = int(out_shape[h_dim]), int(out_shape[w_dim])
    if in_h <= 0 or in_w <= 0 or out_h % in_h != 0 or out_w % in_w != 0:
        return None
    factor_h, factor_w = out_h // in_h, out_w // in_w
    scale_factors = get_arg(node, "scale_factors", Optional[list[float]])
    if scale_factors is not None and (
        len(scale_factors) != 2
        or not all(float(s).is_integer() for s in scale_factors)
        or int(scale_factors[0]) != factor_h
        or int(scale_factors[1]) != factor_w
    ):
        return None
    return factor_h, factor_w


def _compatible_intermediate_qparams(
    ep: ExportedProgram, first: fx.Node, second: fx.Node
) -> bool:
    first_out = get_qparams_from_node(first, "out")
    second_inp = get_qparams_from_node(second, "inp")
    if first_out is None and second_inp is None:
        return True
    if first_out is None or second_inp is None:
        return False

    first_inp = get_qparams_from_node(first, "inp")
    if first_inp is None:
        return False
    # In fused_quant IR, inp_qp.dtype is the dequantized float dtype while
    # out_qp.dtype is the quantized storage dtype.
    storage_dtype = get_arg(first, "inp", fx.Node).meta["val"].dtype
    if first_out.dtype != storage_dtype or first_inp.dtype != second_inp.dtype:
        return False

    if (
        first_inp.quant_min != first_out.quant_min
        or first_inp.quant_max != first_out.quant_max
        or first_out.quant_min != second_inp.quant_min
        or first_out.quant_max != second_inp.quant_max
    ):
        return False

    first_inp_scale = get_constant(ep, first_inp.scale)
    first_out_scale = get_constant(ep, first_out.scale)
    second_inp_scale = get_constant(ep, second_inp.scale)
    first_inp_zp = get_constant(ep, first_inp.zero_point)
    first_out_zp = get_constant(ep, first_out.zero_point)
    second_inp_zp = get_constant(ep, second_inp.zero_point)
    if (
        first_inp_scale is None
        or first_out_scale is None
        or second_inp_scale is None
        or first_inp_zp is None
        or first_out_zp is None
        or second_inp_zp is None
    ):
        return False
    return (
        torch.equal(first_inp_scale, first_out_scale)
        and torch.equal(first_out_scale, second_inp_scale)
        and torch.equal(first_inp_zp, first_out_zp)
        and torch.equal(first_out_zp, second_inp_zp)
    )


class FuseCascadedUpsampleNearest(ExportedProgramPassBase):
    """Merge back-to-back integer-factor ``fused_quant.upsample_nearest2d``
    (or ``upsample_nearest2d_channels_last``) nodes into a single upsample.

    Merging requires exact integer spatial ratios on both stages (fractional
    nearest-neighbor scales are not associative), produces an integer
    ``output_size``, and requires the intermediate quantization join to be an
    identity (either both unquantized or matching ``first.inp``/``first.out``/
    ``second.inp`` qparams).
    """

    def call(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        graph = exported_program.graph
        modified = False

        for target, spatial_dims in _SPATIAL_DIMS.items():
            for node in graph.find_nodes(op="call_function", target=target):
                inp = get_arg(node, "inp", fx.Node)
                if inp.target != target or len(inp.users) != 1:
                    continue

                f1 = _integer_factors(inp, spatial_dims)
                f2 = _integer_factors(node, spatial_dims)
                if f1 is None or f2 is None:
                    continue
                if not _compatible_intermediate_qparams(exported_program, inp, node):
                    continue

                sf1 = get_arg(inp, "scale_factors", Optional[list[float]])
                sf2 = get_arg(node, "scale_factors", Optional[list[float]])
                if sf1 is not None and sf2 is not None:
                    # Both scale_factors are verified exact integers (no decimal part),
                    # so integer multiplication is exact.
                    output_size: Optional[list[int]] = None
                    scale_factors: Optional[list[int]] = [
                        f1[0] * f2[0],
                        f1[1] * f2[1],
                    ]
                else:
                    out_shape = node.meta["val"].shape
                    output_size = [
                        int(out_shape[spatial_dims[0]]),
                        int(out_shape[spatial_dims[1]]),
                    ]
                    scale_factors = None
                new_args: tuple[fx.node.Argument, ...] = (
                    get_arg(inp, "inp", fx.Node),
                    *get_qparams_flat(inp, "inp"),
                    *get_qparams_flat(node, "out"),
                    output_size,
                    scale_factors,
                )
                with graph.inserting_before(node):
                    merged = insert_op_with_source_meta(
                        node, target, new_args, inherit_source_identity=True
                    )
                node.replace_all_uses_with(merged)
                graph.erase_node(node)
                graph.erase_node(inp)
                modified = True

        if modified:
            graph.eliminate_dead_code()
            graph.lint()
            exported_program.graph_module.recompile()
        return ExportedProgramPassResult(exported_program, modified)
