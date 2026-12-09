# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch

from executorch.backends.arm._passes.arm_pass import ArmPass
from executorch.backends.arm._passes.arm_pass_utils import (
    create_node,
    get_param_tensor,
    is_param_node,
)
from executorch.backends.arm.tosa.specification import get_context_spec
from executorch.backends.transforms.fuse_duplicate_users_pass import (
    DO_NOT_FUSE_DUPLICATE_META_KEY,
)
from executorch.backends.transforms.utils import create_constant_placeholder
from executorch.exir import ExportedProgram
from executorch.exir.dialects._ops import ops
from executorch.exir.pass_base import PassResult
from torch.export.graph_signature import InputKind
from torch.fx import GraphModule, Node

TOSA = ops.backend.tosa


def is_narrow_quantized_comparison(node):
    dq = ops.edge.quantized_decomposed.dequantize_per_tensor.default
    q = ops.edge.quantized_decomposed.quantize_per_tensor.default
    inputs = node.all_input_nodes
    if node.target == ops.edge.aten.clamp.Tensor and inputs:
        # MAX/MIN decomposition does not carry qparams on its internal edge.
        if any(n.target != dq or n.args[1] != inputs[0].args[1] for n in inputs):
            return False
    return (
        bool(node.all_input_nodes and node.users)
        and all(
            n.target == dq and n.args[-1] in (torch.int8, torch.int16)
            for n in node.all_input_nodes
        )
        and all(
            n.target == q
            and n.args[0] is node
            and n.args[-1] in (torch.int8, torch.int16)
            for n in node.users
        )
    )


class SplitQuantizedComparisonsPass(ArmPass):
    """Give each quantized comparison output its own rounding and saturation."""

    _passes_required_after = set()

    def call(self, graph_module: GraphModule) -> PassResult:
        targets = (
            ops.edge.aten.abs.default,
            ops.edge.aten.maximum.default,
            ops.edge.aten.minimum.default,
            ops.edge.aten.clamp.default,
            ops.edge.aten.clamp.Tensor,
        )
        graph = graph_module.graph
        modified = False
        for node in list(graph.nodes):
            if node.target not in targets or len(node.users) < 2:
                continue
            if not is_narrow_quantized_comparison(node):
                continue
            # Q/DQ folding and rescale insertion require one output qparam.
            # Keep the cheap comparisons separate through duplicate-node fusion.
            node.meta[DO_NOT_FUSE_DUPLICATE_META_KEY] = True
            for user in list(node.users)[1:]:
                with graph.inserting_before(user):
                    duplicate = graph.node_copy(node, lambda n: n)
                duplicate.meta[DO_NOT_FUSE_DUPLICATE_META_KEY] = True
                user.replace_input_with(node, duplicate)
            modified = True
        if modified:
            graph_module.recompile()
        return PassResult(graph_module, modified)


class NarrowIntegerElementwisePass(ArmPass):
    """Legalize U55 integer comparisons in the narrow activation domain."""

    _passes_required_after = set()

    def __init__(self, exported_program: ExportedProgram):
        super().__init__()
        self.exported_program = exported_program
        self._constant_index = 0

    @staticmethod
    def _dtype(node):
        return node.meta["val"].dtype

    def _node(self, anchor, target, args, dtype, kwargs=None):
        with anchor.graph.inserting_before(anchor):
            node = create_node(anchor.graph, target, args, kwargs, from_node=anchor)
        value = args[0].meta["val"]
        shape = value.shape
        if target in (TOSA.MAXIMUM.default, TOSA.MINIMUM.default):
            shape = torch.broadcast_shapes(shape, args[1].meta["val"].shape)
        node.meta["val"] = value.new_empty(shape, dtype=dtype)
        return node

    def _constant(self, anchor, value, dtype):
        graph = anchor.graph
        data = torch.as_tensor(value, dtype=dtype)
        if data.ndim == 0:
            data = data.reshape(1)
        name = f"b_{anchor.name}_narrow_{self._constant_index}"
        self._constant_index += 1
        with graph.inserting_before(next(iter(graph.nodes))):
            return create_constant_placeholder(
                exp_program=self.exported_program,
                graph=graph,
                kind=InputKind.BUFFER,
                name=name,
                data=data,
                persistent_buffer=True,
            )

    def _identity(self, anchor, value, dtype):
        return self._node(
            anchor,
            TOSA.RESCALE.default,
            (value, [1 << 30], [30], 0, 0),
            dtype,
            {"dtype": dtype},
        )

    @staticmethod
    def _narrow_outputs(node):
        return [
            user
            for user in node.users
            if user.target == TOSA.RESCALE.default
            and user.kwargs["dtype"] in (torch.int8, torch.int16)
            and not user.kwargs.get("input_unsigned", False)
            and not user.kwargs.get("output_unsigned", False)
            and len(user.args[1]) == 1
            and all(s > 0 for s in user.args[1])
        ]

    def _compare(self, anchor, target, inputs, dtype):
        # TOSA requires INT32 MAX/MIN; identity RESCALEs expose a narrow
        # comparison to Vela without changing any integer values.
        #
        #   narrow -> RESCALE32 -> MAX/MIN32 -> RESCALE_narrow
        #                                      |
        #                             native MAX/MIN_narrow
        wide = tuple(self._identity(anchor, n, torch.int32) for n in inputs)
        compare = self._node(anchor, target, wide, torch.int32)
        compare.meta["narrow_integer_elementwise"] = True
        return self._identity(anchor, compare, dtype)

    def _move_rescale(self, node, rescale, inputs, target):
        # Positive RESCALE is monotone, including its rounding and saturation:
        # R(max(a,b)) = max(R(a),R(b)), likewise for min. Keep R unchanged;
        # composing it with an earlier RESCALE can change output rounding.
        #
        #   a32 --.                     a32 -> R8 --.
        #         MAX32 -> R8    ==>                 MAX8 (native)
        #   b32 --'                     b32 -> R8 --'
        dtype = rescale.kwargs["dtype"]
        narrow = [
            self._node(
                rescale,
                TOSA.RESCALE.default,
                (value, *rescale.args[1:]),
                dtype,
                dict(rescale.kwargs),
            )
            for value in inputs
        ]
        result = self._compare(rescale, target, narrow, dtype)
        # Keep a following widening operation out of the native comparison.
        for user in list(rescale.users):
            if (
                user.target == TOSA.RESCALE.default
                and user.kwargs["dtype"] == torch.int32
            ):
                # A legalized comparison consumes the narrow codes through this
                # identity rescale. A CAST here would force a native INT32 input.
                if (
                    user.args[1:] == ([1 << 30], [30], 0, 0)
                    and user.users
                    and all(
                        n.meta.get("narrow_integer_elementwise", False)
                        for n in user.users
                    )
                ):
                    continue
                cast = self._node(
                    user, TOSA.CAST.default, (result, torch.int32), torch.int32
                )
                # INT32 RESCALE requires input_zp=0. CAST preserves raw codes,
                # so center explicitly before applying the unchanged scale.
                zero_point = user.args[3]
                if zero_point != 0:
                    zero = self._constant(
                        user,
                        torch.full((1,) * len(result.meta["val"].shape), zero_point),
                        torch.int32,
                    )
                    cast = self._node(user, TOSA.SUB.default, (cast, zero), torch.int32)
                user.args = (cast, *user.args[1:3], 0, *user.args[4:])
        rescale.replace_all_uses_with(result)
        node.graph.erase_node(rescale)
        if not node.users:
            node.graph.erase_node(node)

    def _abs_range_fits_int16(self, node):
        source = node.args[0]
        if source.target != TOSA.RESCALE.default:
            return False
        origin = source.args[0]
        multipliers, shifts, in_zp, out_zp = source.args[1:]
        dtype = source.kwargs["dtype"]
        if (
            dtype != torch.int32
            or self._dtype(origin) not in (torch.int8, torch.int16)
            or source.kwargs.get("input_unsigned", False)
            or source.kwargs.get("output_unsigned", False)
            or len(shifts) != 1
            or multipliers != [1 << shifts[0]]
            or out_zp != 0
        ):
            return False
        info = torch.iinfo(self._dtype(origin))
        return max(abs(info.min - in_zp), abs(info.max - in_zp)) <= 32767

    def _abs(self, node):
        rescales = self._narrow_outputs(node)
        fits = self._abs_range_fits_int16(node)
        # Negation must not encounter INT32_MIN. A centered narrow activation
        # identity RESCALE proves this even when its absolute value needs 17 bits.
        source = node.args[0]
        centered_narrow = (
            source.target == TOSA.RESCALE.default
            and self._dtype(source.args[0]) in (torch.int8, torch.int16)
            and source.kwargs["dtype"] == torch.int32
            and len(source.args[2]) == 1
            and source.args[1] == [1 << source.args[2][0]]
            and source.args[4] == 0
            and torch.iinfo(self._dtype(source.args[0])).min
            <= source.args[3]
            <= torch.iinfo(self._dtype(source.args[0])).max
            and not source.kwargs.get("input_unsigned", False)
            and not source.kwargs.get("output_unsigned", False)
        )
        if not centered_narrow or (not rescales and not fits):
            return False
        negative = self._node(node, TOSA.NEGATE.default, (source, 0, 0), torch.int32)
        # ABS32 -> R_narrow becomes MAX(R(x), R(-x)) per output path.
        for rescale in rescales:
            self._move_rescale(node, rescale, (source, negative), TOSA.MAXIMUM.default)
        if node.users and fits:
            narrow = [self._identity(node, x, torch.int16) for x in (source, negative)]
            result = self._compare(node, TOSA.MAXIMUM.default, narrow, torch.int16)
            # CAST is a barrier: widening with RESCALE instead can be fused into
            # MAX's OFM, producing an unsupported native mixed-width comparison.
            result = self._node(
                node, TOSA.CAST.default, (result, torch.int32), torch.int32
            )
            node.replace_all_uses_with(result)
            node.graph.erase_node(node)
        return True

    def _bound(self, node):
        integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32)
        casts = (
            TOSA.CAST.default,
            ops.edge.dim_order_ops._to_dim_order_copy.default,
            ops.edge.aten._to_copy.default,
        )
        while isinstance(node, Node) and node.target in casts:
            source = node.args[0]
            source_dtype, target_dtype = self._dtype(source), self._dtype(node)
            # Dtype matching widens constant bounds without changing their values.
            if (
                source_dtype not in integer_dtypes
                or target_dtype not in integer_dtypes
                or torch.iinfo(source_dtype).min < torch.iinfo(target_dtype).min
                or torch.iinfo(source_dtype).max > torch.iinfo(target_dtype).max
            ):
                return None
            node = source
        if not isinstance(node, Node) or not is_param_node(self.exported_program, node):
            return None
        value = get_param_tensor(self.exported_program, node)
        if value is None or value.dtype not in integer_dtypes or value.numel() == 0:
            return None
        return value

    def _clamp(self, node):
        if node.target != TOSA.MINIMUM.default or self._dtype(node) != torch.int32:
            return False
        for inner, high in (node.args, tuple(reversed(node.args))):
            hi = self._bound(high)
            if (
                hi is None
                or not isinstance(inner, Node)
                or inner.target != TOSA.MAXIMUM.default
            ):
                continue
            if len(inner.users) != 1:
                continue
            for source, low in (inner.args, tuple(reversed(inner.args))):
                lo = self._bound(low)
                if (
                    lo is None
                    or lo.min().item() < -32768
                    or lo.max().item() > 32767
                    or hi.min().item() < -32768
                    or hi.max().item() > 32767
                ):
                    continue
                # Saturating x before bounded clamp is exact when both limits
                # fit INT16. scale32=False avoids the TOSA scale32 input-range
                # restriction, so INT32_MIN and INT32_MAX are valid inputs too.
                #
                # x32 -> max(lo32) -> min(hi32)
                # x32 -> saturate16 -> max(lo16) -> min(hi16) -> CAST32
                narrow = self._node(
                    node,
                    TOSA.RESCALE.default,
                    (source, [1 << 14], [14], 0, 0),
                    torch.int16,
                    {"dtype": torch.int16, "scale32": False},
                )
                low16 = self._constant(node, lo, torch.int16)
                high16 = self._constant(node, hi, torch.int16)
                lower = self._compare(
                    node, TOSA.MAXIMUM.default, (narrow, low16), torch.int16
                )
                result = self._compare(
                    node, TOSA.MINIMUM.default, (lower, high16), torch.int16
                )
                result = self._node(
                    node, TOSA.CAST.default, (result, torch.int32), torch.int32
                )
                node.replace_all_uses_with(result)
                node.graph.erase_node(node)
                node.graph.erase_node(inner)
                return True
        return False

    def call(self, graph_module: GraphModule) -> PassResult:
        # U85 supports INT32 directly; this rewrite adds extra rescales there.
        if not get_context_spec().is_U55_subset:
            return PassResult(graph_module, False)
        modified = False
        for node in list(graph_module.graph.nodes):
            modified |= self._clamp(node)
        targets = (TOSA.MAXIMUM.default, TOSA.MINIMUM.default, TOSA.ABS.default)
        for node in reversed(list(graph_module.graph.nodes)):
            if node.target not in targets or self._dtype(node) != torch.int32:
                continue
            if node.meta.get("narrow_integer_elementwise", False):
                continue
            if node.target == TOSA.ABS.default:
                modified |= self._abs(node)
            else:
                for rescale in self._narrow_outputs(node):
                    self._move_rescale(node, rescale, node.args, node.target)
                    modified = True
        for node in graph_module.graph.nodes:
            if (
                node.target in targets
                and self._dtype(node) == torch.int32
                and not node.meta.get("narrow_integer_elementwise", False)
            ):
                raise RuntimeError(
                    f"U55 cannot safely lower INT32 {node.target}; "
                    "a narrow output rescale or bounded activation is required."
                )
        if modified:
            graph_module.graph.eliminate_dead_code()
            graph_module.recompile()
        return PassResult(graph_module, modified)
