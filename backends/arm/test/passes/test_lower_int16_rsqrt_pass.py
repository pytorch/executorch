# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from executorch.backends.arm._passes import InsertTableOpsPass, LowerInt16RsqrtPass
from executorch.backends.arm._passes.arm_pass_manager import ArmPassManager
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir import EdgeCompileConfig, ExportedProgram, to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch.fx import GraphModule


class _SimpleIntModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + x


class _RsqrtModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rsqrt(x)


class _PipelineInspectionPassManager(ArmPassManager):
    def _transform(
        self, exported_program: ExportedProgram, graph_module: GraphModule
    ) -> GraphModule:
        return graph_module


def _clz_nonnegative_i32(value: int) -> int:
    if value == 0:
        return 32
    return 32 - value.bit_length()


def _assert_mul_shift_is_zero(shift) -> None:
    if isinstance(shift, int):
        assert shift == 0
        return

    assert shift.target == exir_ops.backend.tosa.CONST.default
    assert shift.args == ([0], [1], torch.int8)
    assert shift.meta["val"].dtype == torch.int8


def _backend_pass_types(tosa_spec: str) -> list[type]:
    exported_program = torch.export.export(
        _SimpleIntModule().eval(),
        (torch.randint(-8, 8, (4,), dtype=torch.int8),),
        strict=True,
    )
    edge_program = to_edge(exported_program, compile_config=EdgeCompileConfig())
    compile_spec = TosaCompileSpec(tosa_spec)
    pass_manager = _PipelineInspectionPassManager(compile_spec)
    pass_manager.transform_to_backend_pipeline(
        edge_program.exported_program(),
        edge_program.exported_program().graph_module,
    )
    return [type(pass_) for pass_ in pass_manager.passes]


def test_lower_int16_rsqrt_pass_only_added_for_int16_extension() -> None:
    no_int16_passes = _backend_pass_types("TOSA-1.0+INT")
    int16_passes = _backend_pass_types("TOSA-1.0+INT+int16")

    assert LowerInt16RsqrtPass not in no_int16_passes
    assert LowerInt16RsqrtPass in int16_passes
    assert InsertTableOpsPass in int16_passes
    assert int16_passes.index(LowerInt16RsqrtPass) < int16_passes.index(
        InsertTableOpsPass
    )


@pytest.mark.parametrize("output_dtype", (torch.int16, torch.int32))
def test_lower_int16_rsqrt_mul_uses_explicit_zero_shift(output_dtype):
    exported_program = torch.export.export(
        _RsqrtModule(), (torch.ones(4),), strict=True
    )
    edge_program = to_edge(exported_program, compile_config=EdgeCompileConfig())
    program = edge_program.exported_program()
    rsqrt = program.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.edge.aten.rsqrt.default
    )[0]
    source = rsqrt.args[0]
    source.meta["val"] = source.meta["val"].to(dtype=torch.int16)
    rsqrt.meta["val"] = rsqrt.meta["val"].to(dtype=output_dtype)
    output_limit = torch.iinfo(output_dtype).max
    rsqrt.meta.update(
        input_qparams={0: QuantArgs(0.1, 0, -32767, 32767, torch.int16)},
        output_qparams={
            0: QuantArgs(0.1, 0, -output_limit, output_limit, output_dtype)
        },
    )

    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16")
    ):
        result = LowerInt16RsqrtPass(program)(program.graph_module)

    assert result is not None
    result.graph_module.graph.lint()
    multiplications = result.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.backend.tosa.MUL.default
    )
    tables = result.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.backend.tosa.TABLE.default
    )
    assert len(multiplications) == 2
    assert len(tables) == 4
    for node in multiplications:
        _assert_mul_shift_is_zero(node.args[2])


@pytest.mark.parametrize("output_dtype", (torch.int16, torch.int32))
def test_lower_int16_rsqrt_clamps_before_widening(output_dtype):
    exported_program = torch.export.export(
        _RsqrtModule(), (torch.ones(4),), strict=True
    )
    edge_program = to_edge(exported_program, compile_config=EdgeCompileConfig())
    program = edge_program.exported_program()
    rsqrt = program.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.edge.aten.rsqrt.default
    )[0]
    source = rsqrt.args[0]
    source.meta["val"] = source.meta["val"].to(dtype=torch.int16)
    rsqrt.meta["val"] = rsqrt.meta["val"].to(dtype=output_dtype)
    output_limit = torch.iinfo(output_dtype).max
    rsqrt.meta.update(
        input_qparams={0: QuantArgs(0.1, 0, -32767, 32767, torch.int16)},
        output_qparams={
            0: QuantArgs(0.1, 0, -output_limit, output_limit, output_dtype)
        },
    )

    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16")
    ):
        result = LowerInt16RsqrtPass(program)(program.graph_module)

    assert result is not None
    clamps = result.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.backend.tosa.CLAMP.default
    )
    casts = result.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.backend.tosa.CAST.default
    )
    maximums = result.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.backend.tosa.MAXIMUM.default
    )

    assert len(maximums) == 0
    assert len(clamps) >= 2
    assert clamps[0].args[0].name == source.name
    assert clamps[0].args[1:] == (0, 32767)
    assert clamps[1].args[0].name == source.name
    assert clamps[1].args[1:] == (1, 32767)
    assert casts[0].args == (clamps[0], torch.int32)
    assert casts[1].args == (clamps[1], torch.int32)


def test_lower_int16_rsqrt_tables_preserve_half_shift_and_masks():
    half_shift_table = LowerInt16RsqrtPass._generate_clz_half_shift_table()
    zero_mask_table = LowerInt16RsqrtPass._generate_clz_zero_mask_table()
    nonzero_mask_table = LowerInt16RsqrtPass._generate_clz_nonzero_mask_table()

    for raw in range(-(2**15), 2**15):
        x_nonneg = min(max(raw, 0), 32767)
        x_pos = min(max(raw, 1), 32767)
        clz = _clz_nonnegative_i32(x_nonneg)
        table_index = clz + 128

        half_shift = int(half_shift_table[table_index])
        zero_mask = int(zero_mask_table[table_index])
        nonzero_mask = int(nonzero_mask_table[table_index])

        expected_half_shift = 0 if x_nonneg == 0 else (clz - 17) // 2
        assert half_shift == expected_half_shift
        assert zero_mask == int(x_nonneg == 0)
        assert nonzero_mask == int(x_nonneg > 0)
        assert zero_mask + nonzero_mask == 1

        normalized = x_pos << (2 * half_shift)
        if x_nonneg == 0:
            continue

        assert 8192 <= normalized <= 32767
        if half_shift < 7:
            assert x_pos << (2 * (half_shift + 1)) > 32767
