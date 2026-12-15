# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from executorch.backends.arm._passes import InsertTableOpsPass, LowerInt16ReciprocalPass
from executorch.backends.arm._passes.arm_pass_manager import ArmPassManager
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm._passes.tosa_lowering_utils import (
    compute_multiplier_and_shift,
)
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir import EdgeCompileConfig, ExportedProgram, to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch.fx import GraphModule

_QMAX = 32767


class _SimpleIntModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + x


class _ReciprocalModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.reciprocal(x)


class _PipelineInspectionPassManager(ArmPassManager):
    def _transform(
        self, exported_program: ExportedProgram, graph_module: GraphModule
    ) -> GraphModule:
        return graph_module


def _backend_pass_types(tosa_spec: str) -> list[type]:
    exported_program = torch.export.export(
        _SimpleIntModule().eval(),
        (torch.randint(-8, 8, (4,), dtype=torch.int8),),
        strict=True,
    )
    edge_program = to_edge(exported_program, compile_config=EdgeCompileConfig())
    pass_manager = _PipelineInspectionPassManager(TosaCompileSpec(tosa_spec))
    pass_manager.transform_to_backend_pipeline(
        edge_program.exported_program(),
        edge_program.exported_program().graph_module,
    )
    return [type(pass_) for pass_ in pass_manager.passes]


def _qargs(scale: float) -> QuantArgs:
    return QuantArgs(scale, 0, -_QMAX, _QMAX, torch.int16)


def _clz_i32(values: torch.Tensor) -> torch.Tensor:
    """TOSA CLZ for int32 values: 0 for negative, 32 for zero."""
    result = torch.full_like(values, 32)
    positive = values > 0
    bits = torch.floor(torch.log2(values[positive].double())).long() + 1
    result[positive] = 32 - bits
    result[values < 0] = 0
    return result


def _table_i8(values: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return table.long()[values + 128]


def _table_i16(values: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """TOSA int16 TABLE: 513 knots, linear interpolation over 128 codes."""
    index = (values + 32768) >> 7
    fraction = (values + 32768) & 0x7F
    table = table.long()
    return (table[index] << 7) + (table[index + 1] - table[index]) * fraction


def _rescale(values: torch.Tensor, scale: float, qmin: int, qmax: int) -> torch.Tensor:
    """TOSA RESCALE with SINGLE_ROUND and zero points 0."""
    (multiplier,), (shift,) = compute_multiplier_and_shift([scale])
    result = (values * multiplier + (1 << (shift - 1))) >> shift
    return result.clamp(qmin, qmax)


def _emulate(
    codes: torch.Tensor, input_qargs: QuantArgs, output_qargs: QuantArgs
) -> torch.Tensor:
    """Run the graph LowerInt16ReciprocalPass emits on int16 input codes."""
    pass_cls = LowerInt16ReciprocalPass
    k, q_lo = pass_cls.lowering_constants(input_qargs, output_qargs)
    zero_needs_mask = k < output_qargs.qmax
    bits = pass_cls.INTERMEDIATE_BITS

    codes = codes.clamp(input_qargs.qmin, input_qargs.qmax)
    sign_clz = _clz_i32(codes)
    sign = _table_i8(
        sign_clz, pass_cls.generate_clz_sign_table(0 if zero_needs_mask else 1)
    )
    x_pos = (codes * sign).clamp(q_lo, input_qargs.qmax)
    shift = _table_i8(_clz_i32(x_pos), pass_cls.generate_clz_shift_table())
    normalized = x_pos << shift
    assert int(normalized.min()) >= 16384 and int(normalized.max()) <= 32767
    table = _table_i16(normalized, pass_cls.generate_reciprocal_table())
    scaled = _rescale(
        table,
        k * 2.0**bits / (2**7 * pass_cls.TABLE_NUMERATOR),
        -(2**31),
        2**31 - 1,
    )
    unnormalized = scaled << shift
    assert int(unnormalized.max()) < 2**31
    output = _rescale(unnormalized, 2.0**-bits, -32768, 32767) * sign
    if zero_needs_mask:
        zero_mask = _table_i8(sign_clz, pass_cls.generate_clz_zero_mask_table())
        output = output + zero_mask * output_qargs.qmax
    return output


def _reference(codes: torch.Tensor, k: float) -> torch.Tensor:
    safe = torch.where(codes == 0, torch.ones_like(codes), codes)
    reference = torch.round(k / safe.double()).clamp(-_QMAX, _QMAX).long()
    return torch.where(codes == 0, torch.full_like(codes, _QMAX), reference)


def test_lower_int16_reciprocal_pass_only_added_for_int16_extension() -> None:
    no_int16_passes = _backend_pass_types("TOSA-1.0+INT")
    int16_passes = _backend_pass_types("TOSA-1.0+INT+int16")

    assert LowerInt16ReciprocalPass not in no_int16_passes
    assert LowerInt16ReciprocalPass in int16_passes
    assert int16_passes.index(LowerInt16ReciprocalPass) < int16_passes.index(
        InsertTableOpsPass
    )


# Input code where the output saturates: 1 (no saturation inside the range),
# values the generic TABLE handles badly, and the hand-over points between
# normalization shifts.
@pytest.mark.parametrize(
    "saturation_code",
    (0.5, 1, 13, 17, 64, 112, 120, 127, 128, 200, 254, 255, 264, 2000, 2047)
    + (2048, 3000, 4064, 4096, 8192, 16384, 32767, 40000),
)
@pytest.mark.parametrize("input_scale", (2**-16, 3.7e-3, 0.5))
def test_lower_int16_reciprocal_is_within_one_lsb(saturation_code, input_scale):
    input_qargs = _qargs(input_scale)
    output_qargs = _qargs(1.0 / (saturation_code * _QMAX * input_scale))
    k, _ = LowerInt16ReciprocalPass.lowering_constants(input_qargs, output_qargs)
    # -32768 is one code below qmin; the lowering clamps it to -32767.
    codes = torch.arange(-_QMAX - 1, _QMAX + 1, dtype=torch.int64)

    output = _emulate(codes, input_qargs, output_qargs)

    error = (output - _reference(codes.clamp(-_QMAX, _QMAX), k)).abs()
    assert int(error.max()) <= 1, f"max error {int(error.max())} LSB"


def test_lower_int16_reciprocal_tables():
    shift_table = LowerInt16ReciprocalPass.generate_clz_shift_table()
    for value in range(1, _QMAX + 1):
        clz = 32 - value.bit_length()
        normalized = value << int(shift_table[clz + 128])
        assert 16384 <= normalized <= 32767

    table = LowerInt16ReciprocalPass.generate_reciprocal_table()
    assert table.shape == (513,)
    assert int(table.max()) == 32766


def test_lower_int16_reciprocal_input_code_15895() -> None:
    """Input code 15895 with input scale 2**-15 and output scale
    6.291959289228544e-05 must give 32764.

    With TABLE_NUMERATOR = 2**29 the output was 32766.

    """
    input_qargs, output_qargs = _qargs(2**-15), _qargs(6.291959289228544e-05)
    k, _ = LowerInt16ReciprocalPass.lowering_constants(input_qargs, output_qargs)
    codes = torch.arange(-_QMAX, _QMAX + 1, dtype=torch.int64)

    output = _emulate(codes, input_qargs, output_qargs)

    assert int(output[codes == 15895][0]) == 32764
    assert int((output - _reference(codes, k)).abs().max()) <= 1


def test_lower_int16_reciprocal_error_is_below_one_count_for_any_scale() -> None:
    """Bound the error before the final rounding for every input code.

    For |q| = n / 2**shift the output before rounding is (K / q) * (1 + r(n))
    plus the rounding of the int32 RESCALE (0.5 * 2**shift / 2**14), where r(n)
    is the relative error of the interpolated TABLE. K / q is at most 32767 for
    every input code that does not saturate. If the sum stays below one count,
    the rounded output is within one count of the expected value for any input
    and output scale.

    """
    pass_cls = LowerInt16ReciprocalPass
    codes = torch.arange(1, _QMAX + 1, dtype=torch.int64)
    shift = torch.zeros_like(codes)
    while bool(((codes << shift) < 16384).any()):
        shift = torch.where((codes << shift) < 16384, shift + 1, shift)
    normalized = codes << shift
    table = _table_i16(normalized, pass_cls.generate_reciprocal_table())
    relative_error = (
        table.double() * normalized / (2**7 * pass_cls.TABLE_NUMERATOR) - 1.0
    ).abs()
    rescale_error = 0.5 * 2.0**shift / 2**pass_cls.INTERMEDIATE_BITS
    multiplier_error = _QMAX * 2.0**-30

    bound = _QMAX * relative_error + rescale_error + multiplier_error
    assert float(bound.max()) < 1


def _lower(module: torch.nn.Module, input_scale: float, output_scale: float):
    exported_program = torch.export.export(module, (torch.ones(4),), strict=True)
    edge_program = to_edge(exported_program, compile_config=EdgeCompileConfig())
    program = edge_program.exported_program()
    reciprocal = program.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.edge.aten.reciprocal.default
    )[0]
    source = reciprocal.args[0]
    source.meta["val"] = source.meta["val"].to(dtype=torch.int16)
    reciprocal.meta["val"] = reciprocal.meta["val"].to(dtype=torch.int16)
    reciprocal.meta.update(
        input_qparams={0: _qargs(input_scale)},
        output_qparams={0: _qargs(output_scale)},
    )
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16")
    ):
        result = LowerInt16ReciprocalPass(program)(program.graph_module)
    assert result is not None
    result.graph_module.graph.lint()
    return result.graph_module.graph


_ALLOWED_TARGETS = {
    exir_ops.backend.tosa.CAST.default,
    exir_ops.backend.tosa.CLZ.default,
    exir_ops.backend.tosa.CLAMP.default,
    exir_ops.backend.tosa.ADD.default,
    exir_ops.backend.tosa.MUL.default,
    exir_ops.backend.tosa.LOGICAL_LEFT_SHIFT.default,
    exir_ops.backend.tosa.TABLE.default,
    exir_ops.backend.tosa.RESCALE.default,
}


def _emitted_targets(graph) -> list:
    return [node.target for node in graph.nodes if node.op == "call_function"]


@pytest.mark.parametrize(
    "input_scale,output_scale",
    (
        (1e-3, 1.0 / (120 * _QMAX * 1e-3)),  # K >= qmax
        (1e-3, 1.0 / (0.5 * _QMAX * 1e-3)),  # K < qmax: zero needs a mask
    ),
)
def test_lower_int16_reciprocal_emits_only_listed_ops(input_scale, output_scale):
    graph = _lower(_ReciprocalModule(), input_scale, output_scale)

    targets = _emitted_targets(graph)
    assert exir_ops.edge.aten.reciprocal.default not in targets
    assert set(targets) <= _ALLOWED_TARGETS
    for node in graph.find_nodes(
        op="call_function", target=exir_ops.backend.tosa.MUL.default
    ):
        assert node.args[2] == 0
