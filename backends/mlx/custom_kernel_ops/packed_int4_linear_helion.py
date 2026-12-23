# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``mlx::packed_8da4w_linear`` lowered to pinned Helion kernels.

``mlx::packed_8da4w_linear_helion`` takes the raw BF16 activations and
weights of ``packed_8da4w_linear``. Its lowering reads the kernels
``helion/tools/generate_packed_int4_kernels.py`` captured for one chip or for
both NAX and non-NAX chips (``load_kernels`` / ``use_kernels``) and branches on
the call's rows (x's leading dims): the launches compiled for exactly those
rows if there are any, else ``packed_8da4w_linear``'s own lowering. Weights
without Helion kernels, or without any for a static row count, lower as
``packed_8da4w_linear``.

A Helion branch is its launches in order, each reading the activation, its
FP16 codes and their scales (the operator's ``activation_codes_fp16``,
emitted when a launch reads them), the operator's unsigned INT4 codes (one
constant both lowerings read), its scales and offsets transposed group-major
at load, or an earlier launch's outputs; the last writes the linear's output.

Kernels tuned against the operator's NAX kernels (``"nax": true``, the M5's)
run where the runtime's NAX check (``DeviceHasNaxNode``) passes; kernels for
GPUs without NAX (``"nax": false``, M1-M4) run on the check's other side. When
only one side is loaded, the other side runs the operator's lowering; when both
are loaded, a single ``.pte`` carries both and dispatches at runtime via
``DeviceHasNaxNode``. Each side's load-time coefficient transpose runs only on
its own side of the check. A process that sets
``ET_MLX_ENABLE_HELION_LINEAR_KERNELS=0`` (``HelionLinearKernelsEnabledNode``)
before it loads the program runs the operator's lowering everywhere, and
skips the non-NAX load transpose: the runtime reads the variable once per
process, at load for kernels of GPUs without NAX.
"""

import json
import math
from pathlib import Path

import torch
from executorch.backends.mlx.builder.op_helpers import (
    emit_floordiv,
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
    AsTypeNode,
    ContiguousNode,
    HelionLinearKernelsEnabledNode,
    IfNode,
    IntOrVid,
    MetalKernelNode,
    MultiplyNode,
    RMSNormNode,
    SigmoidNode,
    SliceNode,
    TransposeNode,
)
from torch import Tensor
from torch.fx import Node

_KERNELS: dict = {}
#: The exact row counts tried first: decode, DFlash verify, prefill chunks.
_FIRST = {1: 0, 16: 1, 511: 2, 512: 3}


def load_kernels(path, *more) -> None:
    """Use the kernels of one or more ``generate_packed_int4_kernels.py`` JSONs.

    Accepts one path (or comma-separated paths) or multiple path arguments,
    at most one NAX (``"nax": true``) and one non-NAX (``"nax": false``) set
    per weight shape.
    """
    paths = []
    for item in (path, *more):
        if isinstance(item, str) and "," in item:
            paths.extend(p.strip() for p in item.split(",") if p.strip())
        elif isinstance(item, (list, tuple)):
            paths.extend(item)
        else:
            paths.append(item)
    use_kernels(*(json.loads(Path(p).read_text()) for p in paths))


def use_kernels(kernels: dict, *more: dict) -> None:
    """Use kernels as ``generate_packed_int4_kernels.generate`` returns them.

    Accepts one dict (NAX or non-NAX) or two dicts (one NAX and one non-NAX)
    to embed both in a single program dispatched by ``DeviceHasNaxNode``.
    """
    merged: dict[str, dict[bool, dict]] = {}
    for kdict in (kernels, *more):
        for shape_key, entry in kdict.items():
            nax = bool(entry["nax"])
            for spec in entry["exact"]:
                rows = spec["rows"]
                if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
                    raise ValueError(
                        f"Helion kernels for {shape_key} hold a pipeline for "
                        f"{rows!r} rows; row counts must be positive integers"
                    )
            slot = merged.setdefault(shape_key, {})
            if nax in slot:
                kind = "NAX" if nax else "non-NAX"
                raise ValueError(f"duplicate {kind} Helion kernels for {shape_key}")
            slot[nax] = entry
    _KERNELS.clear()
    _KERNELS.update(merged)


def kernels_loaded() -> bool:
    return bool(_KERNELS)


def has_fused_prologue(kind: str) -> bool:
    """Whether loaded Helion kernels carry fused ``rmsnorm_launch`` or ``swiglu_launch``."""
    key = f"{kind}_launch"
    return any(
        key in spec
        for by_nax in _KERNELS.values()
        for entry in by_nax.values()
        for spec in entry["exact"]
    )


@torch.library.custom_op("mlx::packed_8da4w_linear_helion", mutates_args=())
def packed_8da4w_linear_helion(
    x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor
) -> Tensor:
    return operator.packed_8da4w_linear(x, codes, scale, offset)


@packed_8da4w_linear_helion.register_fake
def _fake(x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
    operator._validate(x, codes, scale, offset)
    return x.new_empty((*x.shape[:-1], codes.shape[0]))


@torch.library.custom_op("mlx::rmsnorm_packed_8da4w_linear_helion", mutates_args=())
def rmsnorm_packed_8da4w_linear_helion(
    x: Tensor,
    norm_w: Tensor,
    eps: float,
    codes: Tensor,
    scale: Tensor,
    offset: Tensor,
) -> Tensor:
    y = torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), norm_w.float(), eps).to(
        x.dtype
    )
    return operator.packed_8da4w_linear(y, codes, scale, offset)


@rmsnorm_packed_8da4w_linear_helion.register_fake
def _fake_rmsnorm(
    x: Tensor,
    norm_w: Tensor,
    eps: float,
    codes: Tensor,
    scale: Tensor,
    offset: Tensor,
) -> Tensor:
    operator._validate(x, codes, scale, offset)
    return x.new_empty((*x.shape[:-1], codes.shape[0]))


@torch.library.custom_op("mlx::swiglu_packed_8da4w_linear_helion", mutates_args=())
def swiglu_packed_8da4w_linear_helion(
    gate_up: Tensor, codes: Tensor, scale: Tensor, offset: Tensor
) -> Tensor:
    k = 2 * codes.shape[1]
    g = gate_up[..., :k].float()
    u = gate_up[..., k:].float()
    y = (g * torch.sigmoid(g) * u).to(gate_up.dtype)
    return operator.packed_8da4w_linear(y, codes, scale, offset)


@swiglu_packed_8da4w_linear_helion.register_fake
def _fake_swiglu(
    gate_up: Tensor, codes: Tensor, scale: Tensor, offset: Tensor
) -> Tensor:
    k = 2 * codes.shape[1]
    if gate_up.shape[-1] != 2 * k:
        raise ValueError(f"swiglu gate_up last dim {gate_up.shape[-1]} != 2 * {k}")
    return gate_up.new_empty((*gate_up.shape[:-1], codes.shape[0]))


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


def _emit_unfused_rmsnorm(
    P: MLXProgramBuilder,
    x_slot: Slot,
    norm_w_slot: Slot,
    eps: float,
    out_dtype: torch.dtype,
    norm_w_dtype: torch.dtype,
) -> Slot:
    fp32 = torch_dtype_to_scalar_type(torch.float32)
    dst = torch_dtype_to_scalar_type(out_dtype)
    _, xf = P.make_tmp_slot()
    _, yf = P.make_tmp_slot()
    _, y = P.make_tmp_slot()
    w_slot = norm_w_slot
    if norm_w_dtype != torch.float32:
        _, wf = P.make_tmp_slot()
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(norm_w_slot), out=P.slot_to_tid(wf), scalar_type=fp32
            )
        )
        w_slot = wf
    P.emit(AsTypeNode(x=P.slot_to_tid(x_slot), out=P.slot_to_tid(xf), scalar_type=fp32))
    P.emit(
        RMSNormNode(
            x=P.slot_to_tid(xf),
            out=P.slot_to_tid(yf),
            weight=P.slot_to_tid(w_slot),
            eps=float(eps),
        )
    )
    P.emit(AsTypeNode(x=P.slot_to_tid(yf), out=P.slot_to_tid(y), scalar_type=dst))
    return y


def _emit_unfused_swiglu(
    P: MLXProgramBuilder, gate_up_slot: Slot, k: int, out_dtype: torch.dtype
) -> Slot:
    lit = IntOrVid.from_literal
    fp32 = torch_dtype_to_scalar_type(torch.float32)
    dst = torch_dtype_to_scalar_type(out_dtype)
    _, g = P.make_tmp_slot()
    _, u = P.make_tmp_slot()
    _, gf = P.make_tmp_slot()
    _, uf = P.make_tmp_slot()
    _, sg = P.make_tmp_slot()
    _, silu = P.make_tmp_slot()
    _, prod = P.make_tmp_slot()
    _, y = P.make_tmp_slot()
    P.emit(
        SliceNode(
            x=P.slot_to_tid(gate_up_slot),
            out=P.slot_to_tid(g),
            axis=lit(-1),
            start=lit(0),
            stop=lit(k),
            step=1,
        )
    )
    P.emit(
        SliceNode(
            x=P.slot_to_tid(gate_up_slot),
            out=P.slot_to_tid(u),
            axis=lit(-1),
            start=lit(k),
            stop=lit(2 * k),
            step=1,
        )
    )
    P.emit(AsTypeNode(x=P.slot_to_tid(g), out=P.slot_to_tid(gf), scalar_type=fp32))
    P.emit(AsTypeNode(x=P.slot_to_tid(u), out=P.slot_to_tid(uf), scalar_type=fp32))
    P.emit(SigmoidNode(x=P.slot_to_tid(gf), out=P.slot_to_tid(sg)))
    P.emit(
        MultiplyNode(a=P.slot_to_tid(gf), b=P.slot_to_tid(sg), out=P.slot_to_tid(silu))
    )
    P.emit(
        MultiplyNode(
            a=P.slot_to_tid(silu), b=P.slot_to_tid(uf), out=P.slot_to_tid(prod)
        )
    )
    P.emit(AsTypeNode(x=P.slot_to_tid(prod), out=P.slot_to_tid(y), scalar_type=dst))
    return y


@REGISTRY.register_support_check(
    target=[
        torch.ops.mlx.rmsnorm_packed_8da4w_linear_helion.default,
        torch.ops.mlx.swiglu_packed_8da4w_linear_helion.default,
    ]
)
def _supported_fused(P: MLXProgramBuilder, node: Node) -> bool:
    return True


def _emit_activation_codes_fp16(
    P: MLXProgramBuilder, src_slot: Slot, m: IntOrVid, k: int
) -> tuple[Slot, Slot]:
    lit = IntOrVid.from_literal
    _, q = P.make_tmp_slot()
    _, s = P.make_tmp_slot()
    operator._emit_kernel(
        P,
        "activation_codes_fp16",
        shaders.ACTIVATION_CODES_FP16,
        shaders.ACTIVATION_HEADER,
        {"x": src_slot},
        {
            "q": (q, torch.float16, [m, lit(k)]),
            "s": (s, torch.float32, [m, lit(1)]),
        },
        [lit(256), m],
        256,
        {"K": k, "DIVISOR": 1},
    )
    return q, s


def _should_use_fused_prologue(
    spec: dict,
    prologue_kind: str,
    x_dtype: torch.dtype,
    norm_w_dtype: torch.dtype,
    eps: float,
) -> bool:
    if spec.get(f"{prologue_kind}_launch") is None or x_dtype != torch.bfloat16:
        return False
    if prologue_kind != "rmsnorm":
        return True
    return (
        norm_w_dtype == torch.float32
        and abs(eps - float(spec.get("rmsnorm_eps", 1e-5))) < 1e-12
    )


def _emit_metal_launch_sequence(
    P: MLXProgramBuilder,
    launches: list[dict],
    planes: dict[str, Slot],
    out: Slot,
    out_shape: list[IntOrVid],
    out_dtype: torch.dtype,
    output_spec: list,
) -> None:
    lit = IntOrVid.from_literal
    written = []
    last, result = output_spec
    for i, launch in enumerate(launches):
        outs = {}
        for name, shape, dtype in zip(
            launch["output_names"], launch["output_shapes"], launch["output_dtypes"]
        ):
            if (i, name) == (last, result):
                outs[name] = (out, out_shape, out_dtype)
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
                output_dtypes=[torch_dtype_to_scalar_type(o[2]) for o in outs.values()],
                template_arg_names=[],
                template_arg_kinds=[],
                template_arg_values=[],
            )
        )
        written.append(outs)


def _build_exact_row_chain(
    P: MLXProgramBuilder,
    entry: dict,
    rows: IntOrVid,
    operator_chain: int,
    emit_spec,
) -> int:
    lit = IntOrVid.from_literal
    exact = sorted(
        entry["exact"],
        key=lambda s: (_FIRST.get(s["rows"], len(_FIRST)), s["rows"]),
    )
    if not rows.is_vid:
        (spec,) = [s for s in exact if s["rows"] == rows.literal]
        with P.new_chain() as chain:
            emit_spec(spec, rows)
        return chain
    fewest = min(s["rows"] for s in exact)

    def from_exact(j: int) -> None:
        r = exact[j]["rows"]
        if r == fewest:
            hit = emit_floordiv(P, lit(r), rows)
        else:
            hit = emit_product(
                P, [emit_floordiv(P, rows, lit(r)), emit_floordiv(P, lit(r), rows)]
            )
        with P.new_chain() as kernel:
            emit_spec(exact[j], lit(r))
        if j + 1 == len(exact):
            rest = operator_chain
        else:
            with P.new_chain() as rest:
                from_exact(j + 1)
        P.emit(IfNode(cond=hit, then_chain_idx=kernel, else_chain_idx=rest))

    with P.new_chain() as chain:
        reaches_table = rows if fewest == 1 else emit_floordiv(P, rows, lit(fewest))
        with P.new_chain() as checks:
            from_exact(0)
        P.emit(
            IfNode(
                cond=reaches_table,
                then_chain_idx=checks,
                else_chain_idx=operator_chain,
            )
        )
    return chain


def _lower_fused_impl(
    P: MLXProgramBuilder,
    node: Node,
    prologue_kind: str,
    x_node: Node,
    x_slot: Slot,
    code_node: Node,
    scale_node: Node,
    offset_node: Node,
    scale_slot: Slot,
    offset_slot: Slot,
    norm_w_node: Node | None = None,
    norm_w_slot: Slot | None = None,
    eps: float = 1e-6,
) -> Slot:
    x_meta = x_node.meta["val"]
    norm_w_dtype = (
        norm_w_node.meta["val"].dtype if norm_w_node is not None else torch.float32
    )
    codes_meta = code_node.meta["val"]
    scale_meta = scale_node.meta["val"]
    n, k, groups = codes_meta.shape[0], 2 * codes_meta.shape[1], scale_meta.shape[1]
    leading_dims = x_meta.shape[:-1]
    static_rows = (
        math.prod(leading_dims)
        if all(isinstance(d, int) for d in leading_dims)
        else None
    )
    by_nax = {
        nax: entry
        for nax, entry in _KERNELS.get(f"{n},{k},{k // groups}", {}).items()
        if any(
            static_rows is None or spec["rows"] == static_rows
            for spec in entry["exact"]
        )
    }
    out = P.make_or_get_slot(node)

    def emit_fallback_input() -> Slot:
        if prologue_kind == "rmsnorm":
            return _emit_unfused_rmsnorm(
                P, x_slot, norm_w_slot, eps, x_meta.dtype, norm_w_dtype
            )
        return _emit_unfused_swiglu(P, x_slot, k, x_meta.dtype)

    if not by_nax:
        y_slot = emit_fallback_input()
        return operator._lower_with_input(
            P,
            y_slot,
            x_node,
            code_node,
            scale_node,
            offset_node,
            scale_slot,
            offset_slot,
            out,
        )

    lit = IntOrVid.from_literal
    leading = emit_shape(P, x_node, x_slot, end_dim=-1)
    rows = emit_product(P, leading)
    out_shape = [*leading, lit(n)]
    code_key, codes_t = P.get_placeholder_target_and_tensor(code_node)
    scale_key = P.get_placeholder_target(scale_node)
    offset_key = P.get_placeholder_target(offset_node)
    words = operator._unsigned_codes(P, code_key, codes_t)
    coeffs_by_nax = {}
    if True in by_nax:
        coeffs_by_nax[True] = operator._group_major_coefficients(
            P, (scale_slot, offset_slot), (scale_key, offset_key)
        )
    if False in by_nax:
        coeffs_by_nax[False] = _group_major_without_nax(
            P, (scale_slot, offset_slot), (scale_key, offset_key)
        )

    launch_key = f"{prologue_kind}_launch"

    def emit_spec(spec, m, scales, offsets):
        use_fused = _should_use_fused_prologue(
            spec, prologue_kind, x_meta.dtype, norm_w_dtype, eps
        )
        launches = (
            [spec[launch_key], *spec["launches"][1:]] if use_fused else spec["launches"]
        )
        act_slot = x_slot if use_fused else emit_fallback_input()
        planes = {"x": act_slot, "codes": words, "scale": scales, "offset": offsets}
        if use_fused and norm_w_slot is not None:
            planes["norm_w"] = norm_w_slot
        reads = {src for launch in launches for src in launch["inputs_from"]}
        if reads & {"xq", "s"}:
            planes["xq"], planes["s"] = _emit_activation_codes_fp16(P, act_slot, m, k)
        _emit_metal_launch_sequence(
            P, launches, planes, out, out_shape, x_meta.dtype, spec["output"]
        )

    with P.new_chain() as operator_chain:
        y_slot = emit_fallback_input()
        operator._lower_with_input(
            P,
            y_slot,
            x_node,
            code_node,
            scale_node,
            offset_node,
            scale_slot,
            offset_slot,
            out,
        )

    nax_chain = (
        _build_exact_row_chain(
            P,
            by_nax[True],
            rows,
            operator_chain,
            lambda spec, m: emit_spec(spec, m, *coeffs_by_nax[True]),
        )
        if True in by_nax
        else operator_chain
    )
    no_nax_chain = (
        _build_exact_row_chain(
            P,
            by_nax[False],
            rows,
            operator_chain,
            lambda spec, m: emit_spec(spec, m, *coeffs_by_nax[False]),
        )
        if False in by_nax
        else operator_chain
    )
    has_nax = operator._device_has_nax(P)
    with P.new_chain() as by_device:
        P.emit(
            IfNode(
                cond=has_nax,
                then_chain_idx=nax_chain,
                else_chain_idx=no_nax_chain,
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


@REGISTRY.register(target=[torch.ops.mlx.rmsnorm_packed_8da4w_linear_helion.default])
def _lower_rmsnorm(P: MLXProgramBuilder, node: Node) -> Slot:
    slots = P.args(node)
    return _lower_fused_impl(
        P,
        node,
        "rmsnorm",
        node.args[0],
        slots[0],
        node.args[3],
        node.args[4],
        node.args[5],
        slots[4],
        slots[5],
        norm_w_node=node.args[1],
        norm_w_slot=slots[1],
        eps=float(node.args[2]),
    )


@REGISTRY.register(target=[torch.ops.mlx.swiglu_packed_8da4w_linear_helion.default])
def _lower_swiglu(P: MLXProgramBuilder, node: Node) -> Slot:
    slots = P.args(node)
    return _lower_fused_impl(
        P,
        node,
        "swiglu",
        node.args[0],
        slots[0],
        node.args[1],
        node.args[2],
        node.args[3],
        slots[2],
        slots[3],
    )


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
    leading_dims = x.shape[:-1]
    static_rows = (
        math.prod(leading_dims)
        if all(isinstance(d, int) for d in leading_dims)
        else None
    )
    # A set without launches for the call's rows, any row count or the static
    # one, lowers as if it were not loaded: no checks, and none of its
    # load-time work.
    by_nax = {
        nax: entry
        for nax, entry in _KERNELS.get(f"{n},{k},{k // groups}", {}).items()
        if any(
            static_rows is None or spec["rows"] == static_rows
            for spec in entry["exact"]
        )
    }
    if not by_nax:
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
    coeffs_by_nax = {}
    if True in by_nax:
        coeffs_by_nax[True] = operator._group_major_coefficients(
            P, slots[2:], (scale_key, offset_key)
        )
    if False in by_nax:
        coeffs_by_nax[False] = _group_major_without_nax(
            P, slots[2:], (scale_key, offset_key)
        )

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

    def helion(spec, m, scales, offsets):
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

    # The operator's lowering, once: the branch a missing NAX/non-NAX side
    # takes, and the row counts without kernels jump to it. It releases the raw
    # codes, so it follows the read of them above.
    with P.new_chain() as operator_chain:
        operator._lower(P, node)

    def build_helion_chain(entry, scales, offsets):
        exact = sorted(
            entry["exact"],
            key=lambda s: (_FIRST.get(s["rows"], len(_FIRST)), s["rows"]),
        )
        if not rows.is_vid:
            (spec,) = [s for s in exact if s["rows"] == rows.literal]
            with P.new_chain() as chain:
                helion(spec, rows, scales, offsets)
            return chain
        fewest = min(s["rows"] for s in exact)

        def from_exact(j):
            r = exact[j]["rows"]
            # For rows >= 1, rows // r and r // rows are both nonzero only at
            # r. The checks only run for rows >= fewest, where fewest // rows
            # alone is nonzero only at fewest.
            if r == fewest:
                hit = emit_floordiv(P, lit(r), rows)
            else:
                hit = emit_product(
                    P, [emit_floordiv(P, rows, lit(r)), emit_floordiv(P, lit(r), rows)]
                )
            with P.new_chain() as kernel:
                helion(exact[j], lit(r), scales, offsets)
            if j + 1 == len(exact):
                rest = operator_chain
            else:
                with P.new_chain() as rest:
                    from_exact(j + 1)
            P.emit(IfNode(cond=hit, then_chain_idx=kernel, else_chain_idx=rest))

        # Row counts below every kernel, 0 included, go straight to the
        # operator's lowering, which also reshapes 0 rows. Without a kernel
        # for 1 row this takes one floor division, so that decode does not
        # fail every exact check first.
        with P.new_chain() as chain:
            reaches_table = rows if fewest == 1 else emit_floordiv(P, rows, lit(fewest))
            with P.new_chain() as checks:
                from_exact(0)
            P.emit(
                IfNode(
                    cond=reaches_table,
                    then_chain_idx=checks,
                    else_chain_idx=operator_chain,
                )
            )
        return chain

    nax_chain = (
        build_helion_chain(by_nax[True], *coeffs_by_nax[True])
        if True in by_nax
        else operator_chain
    )
    no_nax_chain = (
        build_helion_chain(by_nax[False], *coeffs_by_nax[False])
        if False in by_nax
        else operator_chain
    )
    # NAX kernels run where the runtime finds NAX; kernels for GPUs without it
    # (M1-M4) only where it does not; neither where the process turns them off.
    has_nax = operator._device_has_nax(P)
    with P.new_chain() as by_device:
        P.emit(
            IfNode(
                cond=has_nax,
                then_chain_idx=nax_chain,
                else_chain_idx=no_nax_chain,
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
