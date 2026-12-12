# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``mlx::packed_8da4w_linear`` lowered to pinned Helion kernels.

``mlx::packed_8da4w_linear_helion`` takes the raw BF16 activations and
weights of ``packed_8da4w_linear``. Its lowering reads the kernels
``helion/tools/generate_packed_int4_kernels.py`` captured for one chip
(``load_kernels``) and branches on the call's rows (x's leading dims): the
launches compiled for exactly those rows if there are any, else
``packed_8da4w_linear``'s own lowering. Weights without Helion kernels lower
as ``packed_8da4w_linear``.

A Helion branch is its launches in order, each reading the activation, its
FP16 codes and their scales (the operator's ``activation_codes_fp16``,
emitted when a launch reads them), the operator's unsigned INT4 codes (one
constant both lowerings read), its scales and offsets transposed group-major
at load, or an earlier launch's outputs; the last writes the linear's output.

Kernels tuned against the operator's NAX kernels (``"nax": true``, the M5's)
run where the runtime's NAX check (``DeviceHasNaxNode``) passes, and the
operator's lowering, carried beside them, everywhere else; kernels for GPUs
without NAX (``"nax": false``, the M4's) run only on the check's other side.
The load transposes the coefficients on the side that runs Helion kernels.
A process that sets ``ET_MLX_ENABLE_HELION_LINEAR_KERNELS=0``
(``HelionLinearKernelsEnabledNode``) before it loads the program runs the
operator's lowering everywhere, and transposes nothing at load: the runtime
reads the variable once per process, at load for kernels of GPUs without NAX.
"""

import json
from pathlib import Path

import torch
from executorch.backends.mlx.builder.op_helpers import (
    emit_floordiv,
    emit_if_else,
    emit_product,
    emit_shape,
    torch_dtype_to_scalar_type,
)
from executorch.backends.mlx.builder.op_registry import REGISTRY
from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
from executorch.backends.mlx.builder.slot_manager import Slot
from executorch.backends.mlx.custom_kernel_ops import (
    packed_int4_linear as operator,
    packed_int4_linear_shaders as shaders,
)
from executorch.backends.mlx.serialization.mlx_graph_schema import (
    ContiguousNode,
    HelionLinearKernelsEnabledNode,
    IfNode,
    IntOrVid,
    MetalKernelNode,
    ReshapeNode,
    TransposeNode,
)
from torch import Tensor
from torch.fx import Node

_KERNELS: dict = {}
#: The exact row counts tried first: decode, DFlash verify, prefill chunks.
_FIRST = {1: 0, 16: 1, 511: 2, 512: 3}


def load_kernels(path) -> None:
    """Use the kernels of a ``generate_packed_int4_kernels.py`` JSON."""
    use_kernels(json.loads(Path(path).read_text()))


def use_kernels(kernels: dict) -> None:
    """Use kernels as ``generate_packed_int4_kernels.generate`` returns them."""
    _KERNELS.clear()
    _KERNELS.update(kernels)


def kernels_loaded() -> bool:
    return bool(_KERNELS)


@torch.library.custom_op("mlx::packed_8da4w_linear_helion", mutates_args=())
def packed_8da4w_linear_helion(
    x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor
) -> Tensor:
    return operator.packed_8da4w_linear(x, codes, scale, offset)


@packed_8da4w_linear_helion.register_fake
def _fake(x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
    operator._validate(x, codes, scale, offset)
    return x.new_empty((*x.shape[:-1], codes.shape[0]))


def _kernels_enabled(P: MLXProgramBuilder, *, init=False) -> IntOrVid:
    _, value = P.make_tmp_value_slot()
    emit = P.emit_init if init else P.emit
    emit(HelionLinearKernelsEnabledNode(out=P.slot_to_vid(value)))
    return P.to_int_or_vid(value)


def _group_major_without_nax(P: MLXProgramBuilder, slots, keys) -> list:
    """The group-major FP16 scales and offsets for kernels of GPUs without
    NAX: transposed at load where the runtime finds no NAX (where it does,
    the operator's lowering runs and builds its own)."""
    result = []
    with P.new_chain() as prepare:
        for slot, source in zip(slots, keys):
            name = f"{source}.group_major_without_nax"
            first_use = name not in P.extra_constants
            dst = P.make_or_get_constant(name, torch.tensor(0, dtype=torch.float16))
            if first_use:
                _, view = P.make_tmp_slot()
                P.emit(
                    TransposeNode(
                        x=P.slot_to_tid(slot), perm=[1, 0], out=P.slot_to_tid(view)
                    )
                )
                P.emit(ContiguousNode(x=P.slot_to_tid(view), out=P.slot_to_tid(dst)))
            result.append(dst)
    with P.new_chain() as skip:
        pass
    has_nax = operator._device_has_nax(P, init=True)
    with P.new_chain() as by_device:
        P.emit(IfNode(cond=has_nax, then_chain_idx=skip, else_chain_idx=prepare))
    P.emit_init(
        IfNode(
            cond=_kernels_enabled(P, init=True),
            then_chain_idx=by_device,
            else_chain_idx=skip,
        )
    )
    return result


@REGISTRY.register_support_check(
    target=[torch.ops.mlx.packed_8da4w_linear_helion.default]
)
def _supported(P: MLXProgramBuilder, node: Node) -> bool:
    # As for the operator: partitioning must not run a lowering that reads or
    # repacks the checkpoint's weights.
    return operator._supported(P, node)


@REGISTRY.register(target=[torch.ops.mlx.packed_8da4w_linear_helion.default])
def _lower(P: MLXProgramBuilder, node: Node) -> Slot:  # noqa: C901
    x, codes, scale, offset = (arg.meta["val"] for arg in node.args)
    operator._validate(x, codes, scale, offset)
    n, k, groups = codes.shape[0], 2 * codes.shape[1], scale.shape[1]
    kernels = _KERNELS.get(f"{n},{k},{k // groups}")
    if not kernels:
        return operator._lower(P, node)
    slots = P.args(node)
    out = P.make_or_get_slot(node)
    lit = IntOrVid.from_literal
    leading = emit_shape(P, node.args[0], slots[0], end_dim=-1)
    rows = emit_product(P, leading)
    out_shape = [*leading, lit(n)]
    code_key, codes_t = P.get_placeholder_target_and_tensor(node.args[1])
    scale_key = P.get_placeholder_target(node.args[2])
    offset_key = P.get_placeholder_target(node.args[3])
    words = operator._unsigned_codes(P, code_key, codes_t)
    nax = kernels["nax"]
    coefficients = (
        operator._group_major_coefficients if nax else _group_major_without_nax
    )
    scales, offsets = coefficients(P, slots[2:], (scale_key, offset_key))

    def activation_codes(m):
        _, q = P.make_tmp_slot()
        _, s = P.make_tmp_slot()
        operator._emit_kernel(
            P,
            "activation_codes_fp16",
            shaders.ACTIVATION_CODES_FP16,
            shaders.ACTIVATION_HEADER,
            {"x": slots[0]},
            {
                "q": (q, torch.float16, [m, lit(k)]),
                "s": (s, torch.float32, [m, lit(1)]),
            },
            [lit(256), m],
            256,
            {"K": k, "DIVISOR": 1},
        )
        return q, s

    def helion(spec, m):
        """The spec's launches in order for m rows; a launch reads each tensor
        as bytes, whatever its own shape for them."""
        planes = {"x": slots[0], "codes": words, "scale": scales, "offset": offsets}
        reads = {src for launch in spec["launches"] for src in launch["inputs_from"]}
        if reads & {"xq", "s"}:
            planes["xq"], planes["s"] = activation_codes(m)
        written = []
        last, result = spec["output"]
        for i, launch in enumerate(spec["launches"]):
            outs = {}
            for name, shape, dtype in zip(
                launch["output_names"], launch["output_shapes"], launch["output_dtypes"]
            ):
                if (i, name) == (last, result):
                    outs[name] = (out, out_shape, x.dtype)
                else:
                    _, slot = P.make_tmp_slot()
                    outs[name] = (slot, [lit(d) for d in shape], getattr(torch, dtype))
            inputs = []
            for src in launch["inputs_from"]:
                if src in planes:
                    inputs.append(planes[src])
                else:
                    at, _, name = src.partition(".")
                    inputs.append(written[int(at.removeprefix("launch"))][name][0])
            P.emit(
                MetalKernelNode(
                    name=launch["name"],
                    source=launch["source"],
                    header=launch["header"],
                    grid=[lit(g) for g in launch["grid"]],
                    threadgroup=[lit(t) for t in launch["threadgroup"]],
                    inputs=[P.slot_to_tid(s) for s in inputs],
                    outputs=[P.slot_to_tid(o[0]) for o in outs.values()],
                    input_names=launch["input_names"],
                    output_names=list(outs),
                    output_shapes_flat=[d for o in outs.values() for d in o[1]],
                    output_shape_lengths=[len(o[1]) for o in outs.values()],
                    output_dtypes=[
                        torch_dtype_to_scalar_type(o[2]) for o in outs.values()
                    ],
                    template_arg_names=[],
                    template_arg_kinds=[],
                    template_arg_values=[],
                )
            )
            written.append(outs)

    # The operator's lowering, once: the branch the NAX check sends away from
    # the kernels, and the row counts without kernels jump to it. It releases
    # the raw codes, so it follows the read of them above.
    with P.new_chain() as operator_chain:
        operator._lower(P, node)

    exact = sorted(
        kernels["exact"], key=lambda s: (_FIRST.get(s["rows"], len(_FIRST)), s["rows"])
    )

    def from_exact(j):
        if j == len(exact):
            return P.emit(
                IfNode(
                    cond=lit(1),
                    then_chain_idx=operator_chain,
                    else_chain_idx=operator_chain,
                )
            )
        r = exact[j]["rows"]
        # For rows >= 1, rows // r and r // rows are both nonzero only at r.
        hit = emit_product(
            P, [emit_floordiv(P, rows, lit(r)), emit_floordiv(P, lit(r), rows)]
        )
        emit_if_else(
            P, hit, lambda: helion(exact[j], lit(r)), lambda: from_exact(j + 1)
        )

    with P.new_chain() as helion_chain:
        emit_if_else(
            P,
            rows,
            lambda: from_exact(0),
            lambda: P.emit(
                ReshapeNode(
                    x=P.slot_to_tid(slots[0]), out=P.slot_to_tid(out), shape=out_shape
                )
            ),
        )
    # NAX kernels run where the runtime finds NAX; kernels for GPUs without it
    # (M4) only where it does not; neither where the process turns them off.
    has_nax = operator._device_has_nax(P)
    with P.new_chain() as by_device:
        P.emit(
            IfNode(
                cond=has_nax,
                then_chain_idx=helion_chain if nax else operator_chain,
                else_chain_idx=operator_chain if nax else helion_chain,
            )
        )
    P.emit(
        IfNode(
            cond=_kernels_enabled(P),
            then_chain_idx=by_device,
            else_chain_idx=operator_chain,
        )
    )
    return out
