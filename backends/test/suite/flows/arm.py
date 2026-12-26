# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Create flows for Arm Backends used to test operator and model suits

from collections.abc import Callable

from executorch.backends.arm.common.arm_compile_spec import ArmCompileSpec
from executorch.backends.arm.quantizer import get_symmetric_quantization_config
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.arm_tester import ArmTester
from executorch.backends.arm.util._factory import create_quantizer
from executorch.backends.test.harness.stages import Quantize
from executorch.backends.test.suite.flow import TestFlow


def _create_arm_flow(
    name: str,
    compile_spec_factory: Callable[[], ArmCompileSpec],
    support_serialize: bool = True,
    quantize: bool = True,
    symmetric_io_quantization: bool = False,
    per_channel_quantization: bool = True,
    use_portable_ops: bool = True,
    timeout: int = 1200,
    xfail_patterns: list[str] | None = None,
    zephyr_target: str | None = None,
    supports_dynamic_shapes: bool = False,
) -> TestFlow:

    def _create_arm_tester(*args, **kwargs) -> ArmTester:
        spec = compile_spec_factory()
        kwargs["compile_spec"] = spec
        return ArmTester(
            *args, **kwargs, use_portable_ops=use_portable_ops, timeout=timeout
        )

    if quantize:

        def create_quantize_stage() -> Quantize:
            spec = compile_spec_factory()
            quantizer = create_quantizer(spec)
            quantization_config = get_symmetric_quantization_config(
                is_per_channel=per_channel_quantization
            )
            if symmetric_io_quantization:
                quantizer.set_io(quantization_config)
            return Quantize(quantizer, quantization_config)  # type: ignore

    return TestFlow(
        name,
        backend="arm",
        tester_factory=_create_arm_tester,
        supports_serialize=support_serialize,
        quantize=quantize,
        quantize_stage_factory=(create_quantize_stage if quantize else False),  # type: ignore
        param_skip_reasons=(
            {}
            if supports_dynamic_shapes
            else {
                "use_dynamic_shapes": {
                    True: "Dynamic shapes are not supported by this Arm flow."
                }
            }
        ),
        xfail_patterns=xfail_patterns or [],
        zephyr_target=zephyr_target,
    )


ARM_TOSA_FP_FLOW = _create_arm_flow(
    "arm_tosa_fp",
    lambda: common.get_tosa_compile_spec(tosa_spec="TOSA-1.1+FP+shape"),
    support_serialize=False,
    quantize=False,
    supports_dynamic_shapes=True,
    xfail_patterns=["test_swin_v2_t[arm_tosa_fp-dynamic_shapes"],
)
ARM_TOSA_INT_FLOW = _create_arm_flow(
    "arm_tosa_int",
    lambda: common.get_tosa_compile_spec(tosa_spec="TOSA-1.0+INT"),
    support_serialize=False,
    quantize=True,
)
ARM_ETHOS_U55_FLOW = _create_arm_flow(
    "arm_ethos_u55",
    lambda: common.get_u55_compile_spec(),
    zephyr_target="ethos-u55",
    quantize=True,
)
ARM_ETHOS_U85_FLOW = _create_arm_flow(
    "arm_ethos_u85",
    lambda: common.get_u85_compile_spec(),
    zephyr_target="ethos-u85",
    quantize=True,
    # Ethos-U85 takes these 3-D convolutions and its output does not match.
    xfail_patterns=["test_conv3d_groups", "test_conv3d_stride"],
)
ARM_VGF_FP_FLOW = _create_arm_flow(
    "arm_vgf_fp",
    lambda: common.get_vgf_compile_spec(tosa_spec="TOSA-1.0+FP"),
    quantize=False,
    use_portable_ops=False,
)
ARM_VGF_INT_FLOW = _create_arm_flow(
    "arm_vgf_int",
    lambda: common.get_vgf_compile_spec(tosa_spec="TOSA-1.0+INT"),
    quantize=True,
    use_portable_ops=False,
)
