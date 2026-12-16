# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from dataclasses import dataclass

import executorch.backends.cortex_m.ops.operators  # noqa: F401
import pytest
import torch
import torch.nn.functional as F
from executorch.backends.arm.quantizer.arm_quantizer_utils import _get_int32_bias_qspec
from executorch.backends.arm.test.common import parametrize
from executorch.backends.cortex_m.library import cmsis_nn
from executorch.backends.cortex_m.quantizer.quantization_configs import (
    CortexMQuantizationConfig,
    INT8_ACTIVATION_PER_TENSOR_QSPEC,
    INT8_PER_CHANNEL_CONFIG,
    INT8_PER_TENSOR_CONFIG,
    INT8_WEIGHT_PER_CHANNEL_TRANSPOSE_QSPEC,
)
from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
from executorch.backends.cortex_m.target_config import CortexM, CortexMTargetConfig
from executorch.backends.cortex_m.test.tester import (
    CortexMTester,
    McuTestCase,
    ramp_tensor,
)
from executorch.backends.cortex_m.utils import pack_int4, requantize_cmsis, unpack_int4
from executorch.backends.test.harness.stages import Quantize, StageType
from executorch.backends.transforms.utils import get_param_tensor
from executorch.exir.dialects._ops import ops as exir_ops
from torchao.quantization.pt2e import MinMaxObserver
from torchao.quantization.pt2e.quantizer import QuantizationSpec


class CortexMLinear(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_linear_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 3,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_linear_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.linear = torch.nn.Linear(*args, bias=False)
        self.linear.weight.data.fill_(1.0)

    def forward(self, x):
        return self.linear(x)


class CortexMLinearX3(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_linear_default": 3,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 4,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 7,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_linear_default": 3,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.linear = torch.nn.Linear(*args, bias=False)
        self.linear.weight.data.fill_(1.0)

    def forward(self, x):
        x = self.linear(x)
        x = self.linear(x)
        x = self.linear(x)
        return x


class CortexMLinearBias(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_linear_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 4,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_linear_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.linear = torch.nn.Linear(*args, bias=True)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        return self.linear(x)


class CortexMLinearClonedBias(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_linear_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 4,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_linear_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=True)

    def forward(self, x):
        return F.linear(x, self.linear.weight, self.linear.bias.clone())


test_cases = {
    "linear_rank1": McuTestCase(
        model=CortexMLinear(1, 2),
        example_inputs=(torch.Tensor([1]),),
    ),
    "linear_rank2_pos": McuTestCase(
        model=CortexMLinear(1, 2),
        example_inputs=(ramp_tensor(-1, 1, (1, 1)),),
    ),
    "linear_rank3_neg": McuTestCase(
        model=CortexMLinear(5, 3),
        example_inputs=(ramp_tensor(-40, 0, (4, 2, 5)),),
    ),
    "linear_rank4": McuTestCase(
        model=CortexMLinear(16, 32),
        example_inputs=(ramp_tensor(-100, 100, (2, 1, 2, 16)),),
    ),
    "linear_rank5": McuTestCase(
        model=CortexMLinear(4, 3),
        example_inputs=(ramp_tensor(-2, 2, (5, 2, 1, 2, 4)),),
    ),
    "linear_bias": McuTestCase(
        model=CortexMLinearBias(61, 37),
        example_inputs=(ramp_tensor(0, 10, (8, 61)),),
    ),
    "linear_x3": McuTestCase(
        model=CortexMLinearX3(4, 4),
        example_inputs=(ramp_tensor(0, 10, (2, 4)),),
    ),
    "linear_cloned_bias": McuTestCase(
        model=CortexMLinearClonedBias(16, 8).eval(),
        example_inputs=(ramp_tensor(-4, 4, (3, 16)),),
    ),
}


@parametrize("test_case", test_cases)
def test_dialect_linear(test_case, cortex_m_target):
    tester = CortexMTester(
        test_case.model, test_case.example_inputs, target_config=cortex_m_target
    )
    tester.test_dialect(
        test_case.model.ops_before_transforms,
        test_case.model.ops_after_transforms,
        qtol=1,
    )


@parametrize("test_case", test_cases)
def test_implementation_linear(test_case, cortex_m_target):
    tester = CortexMTester(
        test_case.model, test_case.example_inputs, target_config=cortex_m_target
    )
    tester.test_implementation(qtol=1)


def _assert_linear_slot_layout(
    program, linear, *, uses_kernel_sum: bool, has_bias: bool
):
    bias_arg, kernel_sum_arg = linear.args[2], linear.args[3]
    if uses_kernel_sum:
        assert kernel_sum_arg is not None
        kernel_sum_tensor = get_param_tensor(program, kernel_sum_arg)
        assert kernel_sum_tensor is not None
        assert kernel_sum_tensor.dtype == torch.int32
        assert bias_arg is None
    else:
        assert kernel_sum_arg is None
        if has_bias:
            assert bias_arg is not None
            bias_tensor = get_param_tensor(program, bias_arg)
            assert bias_tensor is not None
            assert bias_tensor.dtype == torch.int32
        else:
            assert bias_arg is None


def _linear_nodes(tester):
    program = tester.get_artifact(StageType.RUN_PASSES).exported_program()
    return [n for n in program.graph.nodes if "quantized_linear" in str(n.target)]


@pytest.mark.parametrize("cpu", [CortexM.M55, CortexM.M4, CortexM.M0PLUS])
def test_dialect_linear_cloned_bias(cpu):
    case = test_cases["linear_cloned_bias"]
    target_config = CortexMTargetConfig(cpu=cpu)
    tester = CortexMTester(
        case.model,
        case.example_inputs,
        target_config=target_config,
    )
    tester.test_dialect(
        case.model.ops_before_transforms,
        case.model.ops_after_transforms,
        qtol=1,
    )

    program = tester.get_artifact(StageType.RUN_PASSES).exported_program()
    [linear] = _linear_nodes(tester)
    assert linear.target == exir_ops.edge.cortex_m.quantized_linear.default
    _assert_linear_slot_layout(
        program,
        linear,
        uses_kernel_sum=target_config.backend == cmsis_nn.Backend.MVE,
        has_bias=True,
    )


# ---------------------------------------------------------------------------
# Regression: cortex_m::quantized_linear must pick the right CMSIS-NN input
# convention based on the target ISA. `arm_fully_connected_s8` reads
# kernel_sum (ctx.buf) on MVE/Helium and reads the bias argument on DSP/scalar
# paths; the two are mutually exclusive. Previously the pass unconditionally
# emitted the MVE shape, which silently dropped the bias and input-offset
# terms on every non-MVE build. The regression only showed up when those
# terms dominated the int32 accumulator -- i.e., on small-magnitude inputs.
#
# Coverage strategy: a single ISA-parametrized dialect test verifies the
# numeric output against the float reference (catches the dropped-bias bug
# directly), checks ops_after_transforms to confirm the linear lowered, and
# asserts the post-pass node has the value in the slot the configured ISA
# expects -- the structural guard against a regression that emits zero-valued
# kernel_sum on a no-bias DSP path (numerically inert, but wrong shape).
# An additional implementation test drives each configured target through
# the simulator.
# ---------------------------------------------------------------------------


class _SmallMagnitudeLinear(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_linear_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 4,
    }
    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_linear_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self, bias: bool = True):
        super().__init__()
        self.fc = torch.nn.Linear(512, 10, bias=bias)

    def forward(self, x):
        return self.fc(x)


class _SmallMagnitudeLinearNoBias(_SmallMagnitudeLinear):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_linear_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 3,
    }

    def __init__(self):
        super().__init__(bias=False)


def _small_magnitude_input():
    return torch.rand(1, 512) * 0.002


_small_magnitude_calibration = [(_small_magnitude_input(),) for _ in range(8)]


@dataclass(frozen=True)
class _SmallMagnitudeVariant:
    case: McuTestCase
    target_config: CortexMTargetConfig
    uses_kernel_sum: bool
    has_bias: bool


def _small_magnitude_variant(
    model_cls, cpu: CortexM, *, uses_kernel_sum: bool, has_bias: bool
) -> _SmallMagnitudeVariant:
    return _SmallMagnitudeVariant(
        case=McuTestCase(
            model=model_cls().eval(),
            example_inputs=lambda: (_small_magnitude_input(),),
        ),
        target_config=CortexMTargetConfig(cpu=cpu),
        uses_kernel_sum=uses_kernel_sum,
        has_bias=has_bias,
    )


# bias=True covers the regression directly (the bug dropped the bias term);
# bias=False covers the symmetric case where only the input-offset term is
# missing on the non-MVE paths.
small_magnitude_variants = {
    "mve_bias": _small_magnitude_variant(
        _SmallMagnitudeLinear, CortexM.M55, uses_kernel_sum=True, has_bias=True
    ),
    "dsp_bias": _small_magnitude_variant(
        _SmallMagnitudeLinear, CortexM.M4, uses_kernel_sum=False, has_bias=True
    ),
    "scalar_bias": _small_magnitude_variant(
        _SmallMagnitudeLinear, CortexM.M0PLUS, uses_kernel_sum=False, has_bias=True
    ),
    "mve_nobias": _small_magnitude_variant(
        _SmallMagnitudeLinearNoBias, CortexM.M55, uses_kernel_sum=True, has_bias=False
    ),
    "dsp_nobias": _small_magnitude_variant(
        _SmallMagnitudeLinearNoBias, CortexM.M4, uses_kernel_sum=False, has_bias=False
    ),
    "scalar_nobias": _small_magnitude_variant(
        _SmallMagnitudeLinearNoBias,
        CortexM.M0PLUS,
        uses_kernel_sum=False,
        has_bias=False,
    ),
}


@parametrize("variant", small_magnitude_variants)
def test_dialect_linear_small_magnitude(variant: _SmallMagnitudeVariant):
    tester = CortexMTester(
        variant.case.model,
        variant.case.get_example_inputs(),
        target_config=variant.target_config,
    )
    tester.test_dialect(
        ops_before_transforms=variant.case.model.ops_before_transforms,
        ops_after_transforms=variant.case.model.ops_after_transforms,
        qtol=1,
        calibration_samples=_small_magnitude_calibration,
    )

    # Structural guard: numeric divergence catches the original dropped-bias
    # bug, but a future regression that emits zero-valued kernel_sum on a
    # no-bias DSP/scalar path would be numerically inert. Assert the slot the
    # configured ISA actually consumes is populated and the unused one is None.
    module = tester.get_artifact(StageType.RUN_PASSES).exported_program().module()
    linear_target = exir_ops.edge.cortex_m.quantized_linear.default
    [linear_node] = [
        n
        for n in module.graph.nodes
        if n.op == "call_function" and n.target == linear_target
    ]
    _assert_linear_slot_layout(
        tester.get_artifact(StageType.RUN_PASSES).exported_program(),
        linear_node,
        uses_kernel_sum=variant.uses_kernel_sum,
        has_bias=variant.has_bias,
    )


def test_implementation_linear_small_magnitude(cortex_m_target):
    case = McuTestCase(
        model=_SmallMagnitudeLinear().eval(),
        example_inputs=lambda: (_small_magnitude_input(),),
    )
    tester = CortexMTester(
        case.model, case.get_example_inputs(), target_config=cortex_m_target
    )
    tester.test_implementation(qtol=1, calibration_samples=_small_magnitude_calibration)


class CortexMLinearPerChannel(torch.nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        # Spread the row magnitudes so a per-tensor scale would not fit them.
        self.linear.weight.data *= torch.linspace(0.1, 2.0, out_features)[:, None]

    def forward(self, x):
        return self.linear(x)


per_channel_linear_test_cases = {
    "linear_bias": McuTestCase(
        model=CortexMLinearPerChannel(48, 150, bias=True),
        example_inputs=(ramp_tensor(-3, 3, (3, 48)),),
    ),
    "linear_cloned_bias": McuTestCase(
        model=CortexMLinearClonedBias(16, 8).eval(),
        example_inputs=(ramp_tensor(-4, 4, (3, 16)),),
    ),
    "linear_no_bias": McuTestCase(
        model=CortexMLinearPerChannel(32, 20, bias=False),
        example_inputs=(ramp_tensor(-2, 2, (2, 32)),),
    ),
}


def _lower_linear_per_channel(test_case, target_config, config=INT8_PER_CHANNEL_CONFIG):
    tester = CortexMTester(
        test_case.model, test_case.example_inputs, target_config=target_config
    )
    quantizer = CortexMQuantizer().set_node_target(
        torch.ops.aten.linear.default, config
    )
    tester.quantize(Quantize(quantizer))
    tester.export().to_edge().run_passes()
    return tester


@parametrize("test_case", per_channel_linear_test_cases)
@pytest.mark.parametrize("cpu", [CortexM.M55, CortexM.M4, CortexM.M0PLUS])
def test_dialect_linear_per_channel(test_case, cpu):
    tester = _lower_linear_per_channel(test_case, CortexMTargetConfig(cpu=cpu))
    tester.run_method_and_compare_outputs(inputs=test_case.example_inputs, qtol=1)

    program = tester.get_artifact(StageType.RUN_PASSES).exported_program()
    [linear] = _linear_nodes(tester)
    assert linear.target == exir_ops.edge.cortex_m.quantized_linear_per_channel.default
    _assert_linear_slot_layout(
        program,
        linear,
        uses_kernel_sum=CortexMTargetConfig(cpu=cpu).backend == cmsis_nn.Backend.MVE,
        has_bias=test_case.model.linear.bias is not None,
    )
    out_features = test_case.model.linear.out_features
    for requantize_arg in linear.args[7:9]:
        requantize_tensor = get_param_tensor(program, requantize_arg)
        assert requantize_tensor.shape == (out_features,)
        assert requantize_tensor.dtype == torch.int32
    # Per-channel scales make every weight row reach the end of the int8 range.
    weights = get_param_tensor(program, linear.args[1]).to(torch.int32)
    assert set(weights.abs().amax(dim=1).tolist()) <= {127, 128}


@parametrize("test_case", per_channel_linear_test_cases)
def test_implementation_linear_per_channel(test_case, cortex_m_target):
    tester = _lower_linear_per_channel(test_case, cortex_m_target)
    tester.to_executorch().serialize()
    tester.run_method_and_compare_outputs(inputs=test_case.example_inputs, qtol=1)


def test_requantize_cmsis_per_channel():
    # Channel 0 scales by 0.5 (shift 0), channel 1 by 0.25 (shift -1).
    acc = torch.tensor([[4, 5], [5, -5], [-5, -7]], dtype=torch.int32)
    multipliers = torch.tensor([1 << 30, 1 << 30], dtype=torch.int32)
    shifts = torch.tensor([0, -1], dtype=torch.int32)
    expected = torch.tensor([[2, 2], [3, -1], [-2, -2]], dtype=torch.int32)
    assert torch.equal(requantize_cmsis(acc, multipliers, shifts), expected)


def test_dialect_linear_per_channel_single_output_feature(cortex_m_target):
    # One output feature has one scale, which the per-tensor op serves.
    case = McuTestCase(
        model=CortexMLinearPerChannel(16, 1, bias=True),
        example_inputs=(ramp_tensor(-1, 1, (2, 16)),),
    )
    tester = _lower_linear_per_channel(case, cortex_m_target)
    tester.run_method_and_compare_outputs(inputs=case.example_inputs, qtol=1)
    [linear] = _linear_nodes(tester)
    assert linear.target == exir_ops.edge.cortex_m.quantized_linear.default


def test_dialect_linear_rejects_per_channel_weights_off_axis_0(cortex_m_target):
    # Per-input-feature scales cannot requantize per output feature, so the
    # linear falls through to the default per-tensor config.
    axis_1_config = CortexMQuantizationConfig(
        INT8_ACTIVATION_PER_TENSOR_QSPEC,
        INT8_ACTIVATION_PER_TENSOR_QSPEC,
        INT8_WEIGHT_PER_CHANNEL_TRANSPOSE_QSPEC,
        None,
    )
    case = per_channel_linear_test_cases["linear_no_bias"]
    tester = _lower_linear_per_channel(case, cortex_m_target, axis_1_config)
    tester.run_method_and_compare_outputs(inputs=case.example_inputs, qtol=1)
    [linear] = _linear_nodes(tester)
    assert linear.target == exir_ops.edge.cortex_m.quantized_linear.default


def test_dialect_linear_per_channel_keeps_fused_relu(cortex_m_target):
    # set_node_target selects the linear; the relu after it must still match
    # as part of the linear + relu pattern and fold into the linear.
    case = McuTestCase(
        model=torch.nn.Sequential(
            CortexMLinearPerChannel(24, 12, bias=True), torch.nn.ReLU()
        ),
        example_inputs=(ramp_tensor(-2, 2, (2, 24)),),
    )
    tester = _lower_linear_per_channel(case, cortex_m_target)
    tester.run_method_and_compare_outputs(inputs=case.example_inputs, qtol=1)
    program = tester.get_artifact(StageType.RUN_PASSES).exported_program()
    targets = [str(n.target) for n in program.graph.nodes if n.op == "call_function"]
    assert any("quantized_linear_per_channel" in t for t in targets)
    assert not any("relu" in t for t in targets)


def _per_tensor_int4_linear_config(qmin=-8, qmax=7):
    weight_qspec = QuantizationSpec(
        dtype=torch.int8,
        observer_or_fake_quant_ctr=MinMaxObserver,
        qscheme=torch.per_tensor_symmetric,
        quant_min=qmin,
        quant_max=qmax,
    )
    return CortexMQuantizationConfig(
        INT8_PER_TENSOR_CONFIG.input_activation,
        INT8_PER_TENSOR_CONFIG.output_activation,
        weight_qspec,
        _get_int32_bias_qspec,
        f"test_int{qmax - qmin + 1}_weight_per_tensor",
    )


class _W4Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        with torch.no_grad():
            self.linear.weight.copy_(
                torch.linspace(
                    -1.0,
                    1.0,
                    steps=in_features * out_features,
                ).reshape(out_features, in_features)
            )
            if bias:
                self.linear.bias.copy_(torch.linspace(-0.2, 0.2, out_features))

    def forward(self, x):
        return self.linear(x)


def _lower_linear_w4a8(test_case, target_config, qmin=-8, qmax=7):
    tester = CortexMTester(
        test_case.model,
        test_case.example_inputs,
        target_config=target_config,
    )
    quantizer = CortexMQuantizer().set_node_target(
        torch.ops.aten.linear.default,
        _per_tensor_int4_linear_config(qmin, qmax),
    )
    tester.quantize(Quantize(quantizer))
    tester.export().to_edge().run_passes()
    return tester


def test_pack_int4_signed_nibbles():
    weights = torch.tensor([-8, 7, -1, 0, 1], dtype=torch.int8)
    packed = pack_int4(weights)
    assert packed.dtype == torch.int8
    assert packed.numel() == 3
    torch.testing.assert_close(unpack_int4(packed, weights.shape), weights)
    assert packed.view(torch.uint8)[-1].item() >> 4 == 0


def test_pack_int4_encodes_boundaries_and_rejects_out_of_range():
    values = torch.tensor([-8, 7, -1, 0, 7], dtype=torch.int8)
    packed = pack_int4(values)
    assert packed.view(torch.uint8).tolist() == [0x78, 0x0F, 0x07]
    torch.testing.assert_close(unpack_int4(packed, values.shape), values)
    with pytest.raises(ValueError, match=r"\[-8, 7\]"):
        pack_int4(torch.tensor([-9, 0], dtype=torch.int8))
    with pytest.raises(ValueError, match=r"\[-8, 7\]"):
        pack_int4(torch.tensor([0, 8], dtype=torch.int8))
    with pytest.raises(ValueError, match="expected 3 packed bytes"):
        unpack_int4(packed[:2], (1, 5))
    invalid_padding = packed.clone()
    invalid_padding.view(torch.uint8)[-1] |= 0x10
    with pytest.raises(ValueError, match="unused high nibble must be zero"):
        unpack_int4(invalid_padding, (1, 5))
    with pytest.raises(ValueError, match="exactly two signed int4 values"):
        torch.ops.cortex_m.quantized_linear_s4.default(
            torch.zeros((1, 5), dtype=torch.int8),
            packed[:2],
            None,
            [1, 5],
            0,
            0,
            1 << 30,
            0,
            127,
            -128,
        )


def test_quantized_linear_s4_reference_with_offsets_and_saturation():
    input = torch.tensor([[-8, -4, 0, 4, 8], [4, 0, -4, -8, 0]], dtype=torch.int8)
    weights = torch.tensor([[-8, 7, -1, 0, 1], [1, -3, 5, 2, -8]], dtype=torch.int8)
    bias = torch.tensor([2, -4], dtype=torch.int32)
    output = torch.ops.cortex_m.quantized_linear_s4.default(
        input,
        pack_int4(weights),
        bias,
        list(weights.shape),
        2,
        3,
        1 << 30,
        0,
        9,
        -9,
    )

    expected = torch.empty((2, 2), dtype=torch.int8)
    for batch in range(input.shape[0]):
        for channel in range(weights.shape[0]):
            accumulator = int(bias[channel])
            for feature in range(input.shape[1]):
                accumulator += (int(input[batch, feature]) + 2) * int(
                    weights[channel, feature]
                )
            assert accumulator % 2 == 0
            expected[batch, channel] = max(-9, min(9, accumulator // 2 + 3))
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "in_features,out_features,batches,bias",
    [(4, 3, 1, False), (5, 5, 2, True)],
)
def test_dialect_linear_a8w4(in_features, out_features, batches, bias, cortex_m_target):
    model = _W4Linear(in_features, out_features, bias).eval()
    example_inputs = (
        torch.linspace(-0.5, 0.5, batches * in_features).reshape(batches, in_features),
    )
    case = McuTestCase(model=model, example_inputs=example_inputs)
    tester = _lower_linear_w4a8(case, cortex_m_target)
    tester.run_method_and_compare_outputs(inputs=example_inputs, qtol=1)

    program = tester.get_artifact(StageType.RUN_PASSES).exported_program()
    [linear] = _linear_nodes(tester)
    assert linear.target == exir_ops.edge.cortex_m.quantized_linear_s4.default
    assert list(linear.args[3]) == [out_features, in_features]
    packed = get_param_tensor(program, linear.args[1])
    assert packed is not None
    assert packed.dim() == 1
    assert packed.numel() == (in_features * out_features + 1) // 2
    assert unpack_int4(packed, (out_features, in_features)).min() >= -8
    assert unpack_int4(packed, (out_features, in_features)).max() <= 7
    constants = (*program.state_dict.values(), *program.constants.values())
    assert (
        sum(
            isinstance(value, torch.Tensor) and value.dtype == torch.int8
            for value in constants
        )
        == 1
    )


def test_dialect_linear_a8w4_falls_back_when_weights_need_more_than_4_bits(
    cortex_m_target,
):
    model = _W4Linear(5, 3, bias=True).eval()
    example_inputs = (torch.linspace(-0.5, 0.5, 10).reshape(2, 5),)
    case = McuTestCase(model=model, example_inputs=example_inputs)
    tester = _lower_linear_w4a8(case, cortex_m_target, qmin=-16, qmax=15)
    [linear] = _linear_nodes(tester)
    assert linear.target == exir_ops.edge.cortex_m.quantized_linear.default


def test_implementation_linear_a8w4(cortex_m_target):
    model = _W4Linear(5, 5, bias=True).eval()
    example_inputs = (torch.linspace(-0.5, 0.5, 10).reshape(2, 5),)
    case = McuTestCase(model=model, example_inputs=example_inputs)
    tester = _lower_linear_w4a8(case, cortex_m_target)
    tester.to_executorch().serialize()
    tester.run_method_and_compare_outputs(inputs=example_inputs, qtol=1)
