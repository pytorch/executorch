# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import ClassVar, Dict, Tuple

import pytest
import torch
from executorch.backends.arm._passes.fold_qdq_with_annotated_qparams_pass import (
    FoldAndAnnotateQParamsPass,
)
from executorch.backends.arm._passes.insert_table_ops import InsertTableOpsPass
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm.quantizer import (
    get_symmetric_a16w8_quantization_config,
    TOSAQuantizer,
)
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.quantize import ArmQuantize
from executorch.backends.arm.test.tester.test_pipeline import PassPipeline
from executorch.backends.test.harness.stages import StageType
from executorch.exir.dialects._ops import ops as exir_ops

input_t = Tuple[torch.Tensor]  # Input x


class Sigmoid(torch.nn.Module):
    test_data: ClassVar[Dict[str, input_t]] = {
        "rand": (torch.rand(4),),
    }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.sigmoid()


@common.parametrize("test_data", Sigmoid.test_data)
@pytest.mark.parametrize("activation_dtype", (torch.int8, torch.int16))
def test_insert_table_ops_tosa_INT(test_data: input_t, activation_dtype) -> None:
    module = Sigmoid()
    source_metadata = {
        "nn_module_stack": {"sigmoid": ("sigmoid", torch.nn.Sigmoid)},
        "source_fn_stack": [("sigmoid", torch.sigmoid)],
        "debug_handle": 987654321,
    }
    source_trace = "originating sigmoid stack trace"

    def set_source_metadata(
        ep: torch.export.ExportedProgram,
    ) -> torch.export.ExportedProgram:
        (source,) = [
            node
            for node in ep.graph.nodes
            if node.target == exir_ops.edge.aten.sigmoid.default
        ]
        source.meta.update(source_metadata)
        source.meta["stack_trace"] = source_trace
        return ep

    pipeline = PassPipeline[input_t](
        module,
        test_data,
        quantize=True,
        ops_before_pass={"executorch_exir_dialects_edge__ops_aten_sigmoid_default": 1},
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 1,
            "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 1,
            "backend__ops_tosa_TABLE_default": 1,
        },
        ops_not_after_pass=["executorch_exir_dialects_edge__ops_aten_sigmoid_default"],
        pass_list=[FoldAndAnnotateQParamsPass],
        pass_functions=[set_source_metadata],
        passes_with_exported_program=[InsertTableOpsPass],
        tosa_extensions=["int16"] if activation_dtype == torch.int16 else [],
    )
    if activation_dtype == torch.int16:
        quantizer = TOSAQuantizer(pipeline.tosa_spec)
        config = get_symmetric_a16w8_quantization_config()
        quantizer.set_global(config)
        pipeline.change_args(
            "quantize", ArmQuantize(quantizer, quantization_config=config)
        )
    pipeline.pop_stage(-1)  # Do not compare output

    pipeline.run()

    ep = pipeline.tester.get_artifact(StageType.RUN_PASSES).exported_program()
    targets = [exir_ops.backend.tosa.TABLE.default]
    if activation_dtype == torch.int16:
        targets.append(exir_ops.backend.tosa.RESCALE.default)
    for target in targets:
        (generated,) = [node for node in ep.graph.nodes if node.target == target]
        for key, value in source_metadata.items():
            assert generated.meta.get(key) == value, (generated.name, key)
        assert source_trace in generated.meta.get("stack_trace", "")


def test_generate_8bit_table_domain_covers_full_int8_range() -> None:
    table_domain = InsertTableOpsPass._get_8bit_table_domain()
    expected_domain = torch.arange(-128, 128, dtype=torch.int16)

    assert table_domain.dtype == torch.int8
    assert table_domain.shape == torch.Size((256,))
    assert torch.equal(table_domain.to(dtype=torch.int16), expected_domain)


def test_generate_8bit_table_values_matches_reference_for_qmin_minus_127() -> None:
    input_qargs = QuantArgs(
        scale=0.15988604724407196,
        zp=-17,
        qmin=-127,
        qmax=127,
        dtype=torch.int8,
    )
    output_qargs = QuantArgs(
        scale=0.0039350856095552444,
        zp=-127,
        qmin=-127,
        qmax=127,
        dtype=torch.int8,
    )

    insert_table_ops_pass = object.__new__(InsertTableOpsPass)
    lut_values, lshift = insert_table_ops_pass.generate_8bit_table_values(
        torch.sigmoid,
        input_qargs,
        output_qargs,
    )

    expected_domain = (
        torch.arange(-128, 128, dtype=torch.int16)
        .clamp(input_qargs.qmin, input_qargs.qmax)
        .to(dtype=torch.int8)
    )
    expected_lut_values = output_qargs.quantize_value(
        torch.sigmoid(input_qargs.dequantize_value(expected_domain))
    ).to(dtype=torch.int8)
    zero_input_code = input_qargs.get_zp_per_tensor()
    zero_input_index = zero_input_code - torch.iinfo(torch.int8).min
    expected_zero_output = int(
        output_qargs.quantize_value(torch.tensor([0.5], dtype=torch.float32))[0]
    )

    assert lshift == 0
    assert torch.equal(lut_values, expected_lut_values)
    assert int(lut_values[0]) == int(lut_values[1])
    assert int(lut_values[zero_input_index]) == expected_zero_output


def test_generate_16bit_identity_table_is_antisymmetric() -> None:
    """Equal zero-point-zero qparams produce an antisymmetric full-range LUT.

    The two outer entries are the exception: the one below qmin = -32767
    continues the first segment to -32768, and the virtual endpoint at code
    32768 is capped at the int16 maximum.

    """
    qargs = QuantArgs(
        scale=1.0,
        zp=0,
        qmin=-32767,
        qmax=32767,
        dtype=torch.int16,
    )

    lut_values, lshift = InsertTableOpsPass.generate_16_bit_table_values(
        torch.nn.Identity(),
        qargs,
        qargs,
    )

    assert lshift == -7
    assert int(lut_values[0]) == -32768
    assert int(lut_values[-1]) == 32767
    for i in range(1, len(lut_values) // 2):
        neg_value = int(lut_values[i])
        pos_value = int(lut_values[~i])
        assert neg_value == -pos_value, (
            "Expected a zero-point-zero identity LUT to be antisymmetric, but "
            f"lut_values[{i}]={neg_value} and "
            f"lut_values[{~i}]={pos_value}"
        )


def test_generate_16bit_full_range_identity_table_applies_zero_point_delta() -> None:
    """Changing only zero point offsets each LUT value by output_zp - input_zp."""
    input_qargs = QuantArgs(
        scale=1.0,
        zp=1,
        qmin=-32767,
        qmax=32767,
        dtype=torch.int16,
    )
    output_qargs = QuantArgs(
        scale=1.0,
        zp=-1,
        qmin=-32767,
        qmax=32767,
        dtype=torch.int16,
    )

    lut_values, lshift = InsertTableOpsPass.generate_16_bit_table_values(
        torch.nn.Identity(),
        input_qargs,
        output_qargs,
    )

    table_input_codes = torch.arange(-32768, 32769, 128, dtype=torch.int32)
    zero_point_delta = (
        output_qargs.get_zp_per_tensor() - input_qargs.get_zp_per_tensor()
    )
    expected_lut_values = (table_input_codes + zero_point_delta).clamp(
        output_qargs.qmin,
        output_qargs.qmax,
    )
    # The entry below qmin continues the first segment's line rather than being
    # clamped to the output range.
    expected_lut_values[0] = -32768

    assert lshift == -7
    assert torch.equal(lut_values.to(torch.int32), expected_lut_values)


def test_generate_16bit_full_range_identity_table_applies_scale_ratio() -> None:
    """Changing only scale multiplies each LUT value by input / output scale."""
    input_qargs = QuantArgs(
        scale=0.5,
        zp=0,
        qmin=-32767,
        qmax=32767,
        dtype=torch.int16,
    )
    output_qargs = QuantArgs(
        scale=1.0,
        zp=0,
        qmin=-32767,
        qmax=32767,
        dtype=torch.int16,
    )

    lut_values, lshift = InsertTableOpsPass.generate_16_bit_table_values(
        torch.nn.Identity(),
        input_qargs,
        output_qargs,
    )

    table_input_codes = torch.arange(-32768, 32769, 128, dtype=torch.int32)
    scale_ratio = (
        input_qargs.get_scale_per_tensor() / output_qargs.get_scale_per_tensor()
    )
    expected_lut_values = (table_input_codes * scale_ratio).round().to(torch.int32)

    assert lshift == -7
    assert torch.equal(lut_values.to(torch.int32), expected_lut_values)


def test_generate_16bit_table_clamps_endpoint_for_restricted_range() -> None:
    """Entries past a knot-aligned restricted qmax repeat the value at qmax."""
    input_qargs = QuantArgs(
        scale=1.0,
        zp=0,
        qmin=-32767,
        qmax=30080,
        dtype=torch.int16,
    )
    output_qargs = QuantArgs(
        scale=1.0,
        zp=0,
        qmin=-32767,
        qmax=32767,
        dtype=torch.int16,
    )

    lut_values, lshift = InsertTableOpsPass.generate_16_bit_table_values(
        torch.nn.Identity(),
        input_qargs,
        output_qargs,
    )

    assert lshift == -7
    assert int(lut_values[-1]) == input_qargs.qmax


def _table_outputs(lut_values: torch.Tensor) -> torch.Tensor:
    """Outputs of an INT16 TOSA.TABLE and the RESCALE by 2**-7 after it, for
    every input code from -32768 to 32767.
    """
    offset = torch.arange(65536, dtype=torch.int64)  # input code + 32768
    lut = lut_values.to(torch.int64)
    base = lut[offset >> 7]
    wide = (base << 7) + (lut[(offset >> 7) + 1] - base) * (offset & 0x7F)
    return (wide + 64) >> 7


def test_generate_16bit_table_keeps_tosa_knots_for_restricted_range() -> None:
    """A restricted input range keeps each entry at the code TOSA reads it for.

    So the identity table is exact for every valid input code.

    """
    input_qargs = QuantArgs(
        scale=1.0,
        zp=0,
        qmin=-32767,
        qmax=30000,
        dtype=torch.int16,
    )
    output_qargs = QuantArgs(
        scale=1.0,
        zp=0,
        qmin=-32767,
        qmax=32767,
        dtype=torch.int16,
    )

    lut_values, lshift = InsertTableOpsPass.generate_16_bit_table_values(
        torch.nn.Identity(),
        input_qargs,
        output_qargs,
    )

    codes = torch.arange(input_qargs.qmin, input_qargs.qmax + 1)
    assert lshift == -7
    assert torch.equal(_table_outputs(lut_values)[codes + 32768], codes)


@pytest.mark.parametrize(
    "qmin, qmax",
    [(-32767, 30000), (-32767, 30016), (-30000, 30016), (-1000, 1000), (-200, -100)],
)
def test_generate_16bit_identity_table_is_exact_for_shared_restricted_range(
    qmin: int, qmax: int
) -> None:
    """Input and output sharing a restricted range keep the edges exact.

    The entries just outside the range must not be clamped to the output range,
    or the edge segments bend.

    """
    qargs = QuantArgs(scale=1.0, zp=0, qmin=qmin, qmax=qmax, dtype=torch.int16)

    lut_values, lshift = InsertTableOpsPass.generate_16_bit_table_values(
        torch.nn.Identity(),
        qargs,
        qargs,
    )

    codes = torch.arange(qmin, qmax + 1)
    assert lshift == -7
    assert torch.equal(_table_outputs(lut_values)[codes + 32768], codes)


def test_generate_16bit_sigmoid_table_with_scale_and_zero_point() -> None:
    """Sigmoid with non-unit scales and zero points stays within 1 LSB.

    A non-identity op with both qparams non-trivial catches a mix-up between
    code space and real space at every valid input code.

    """
    input_qargs = QuantArgs(
        scale=4.0 / 32767, zp=500, qmin=-20000, qmax=25000, dtype=torch.int16
    )
    output_qargs = QuantArgs(
        scale=1.0 / 60000, zp=-30000, qmin=-30000, qmax=30000, dtype=torch.int16
    )

    lut_values, lshift = InsertTableOpsPass.generate_16_bit_table_values(
        torch.sigmoid,
        input_qargs,
        output_qargs,
    )

    codes = torch.arange(input_qargs.qmin, input_qargs.qmax + 1)
    real = (
        codes.to(torch.float64) - input_qargs.get_zp_per_tensor()
    ) * input_qargs.get_scale_per_tensor()
    expected = (
        torch.sigmoid(real) / output_qargs.get_scale_per_tensor()
        + output_qargs.get_zp_per_tensor()
    ).round()
    error = _table_outputs(lut_values)[codes + 32768] - expected.to(torch.int64)
    assert lshift == -7
    assert int(error.abs().max()) <= 1


def test_generate_16bit_table_does_not_evaluate_op_past_its_domain() -> None:
    """An entry past the op's domain continues the edge segment instead.

    The knot above a restricted qmax can sit past an op's domain, here asin at
    1.0027. The outputs at the top of the range must stay monotonic, and both
    ends must match the quantized op.

    """
    input_qargs = QuantArgs(
        scale=1.0 / 30001, zp=0, qmin=-30001, qmax=30001, dtype=torch.int16
    )
    output_qargs = QuantArgs(
        scale=(math.pi / 2) / 16384, zp=0, qmin=-32767, qmax=32767, dtype=torch.int16
    )

    lut_values, lshift = InsertTableOpsPass.generate_16_bit_table_values(
        torch.asin,
        input_qargs,
        output_qargs,
    )

    outputs = _table_outputs(lut_values)
    top = torch.arange(29952, input_qargs.qmax + 1)
    assert lshift == -7
    assert bool((outputs[top[1:] + 32768] >= outputs[top[:-1] + 32768]).all())
    ends = torch.tensor([input_qargs.qmin, input_qargs.qmax], dtype=torch.int16)
    expected_ends = output_qargs.quantize_value(
        torch.asin(input_qargs.dequantize_value(ends))
    ).to(torch.int64)
    assert torch.equal(outputs[ends.to(torch.int64) + 32768], expected_ends)
