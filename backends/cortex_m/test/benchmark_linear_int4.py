# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export and measure packed W4A8 linear storage and output accuracy.

Run from the ExecuTorch repository root:
    python backends/cortex_m/test/benchmark_linear_int4.py --output-dir /tmp/w4a8

Pass --execute-target to run each serialized model on the configured Cortex-M
FVP and report runtime-versus-Python-reference output differences. This script
does not report host latency or infer Cortex-M cycle counts.
"""

import argparse
import json
from pathlib import Path

import torch
from executorch.backends.arm.quantizer.arm_quantizer_utils import _get_int32_bias_qspec
from executorch.backends.cortex_m.ops import (  # noqa: F401
    operators as _cortex_m_operators,
)
from executorch.backends.cortex_m.quantizer.quantization_configs import (
    CortexMQuantizationConfig,
    INT8_PER_TENSOR_CONFIG,
)
from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
from executorch.backends.cortex_m.target_config import CortexM, CortexMTargetConfig
from executorch.backends.cortex_m.test.tester import CortexMTester
from executorch.backends.cortex_m.utils import requantize_cmsis, unpack_int4
from executorch.backends.test.harness.stages import Quantize, StageType
from executorch.backends.transforms.utils import get_param_tensor
from torchao.quantization.pt2e import MinMaxObserver
from torchao.quantization.pt2e.quantizer import QuantizationSpec


class Linear(torch.nn.Module):
    """Linear module with deterministic parameters for serialization benchmarks."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        with torch.no_grad():
            self.linear.weight.copy_(
                torch.linspace(-1.0, 1.0, in_features * out_features).reshape(
                    out_features, in_features
                )
            )
            self.linear.bias.copy_(torch.linspace(-0.2, 0.2, out_features))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Return the model's linear output."""
        return self.linear(input)


def _config(qmin: int, qmax: int) -> CortexMQuantizationConfig:
    weight = QuantizationSpec(
        dtype=torch.int8,
        observer_or_fake_quant_ctr=MinMaxObserver,
        qscheme=torch.per_tensor_symmetric,
        quant_min=qmin,
        quant_max=qmax,
    )
    return CortexMQuantizationConfig(
        INT8_PER_TENSOR_CONFIG.input_activation,
        INT8_PER_TENSOR_CONFIG.output_activation,
        weight,
        _get_int32_bias_qspec,
        f"benchmark_w{qmax - qmin + 1}a8",
    )


def _max_abs_difference(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.to(torch.float64) - right.to(torch.float64)).abs().max())


def _integer_linear_reference(
    program, linear_node, inputs: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    is_packed = "quantized_linear_s4" in str(linear_node.target)
    weights = get_param_tensor(program, linear_node.args[1])
    if weights is None:
        raise RuntimeError("Could not retrieve lowered linear weights")
    if is_packed:
        weights = unpack_int4(weights, linear_node.args[3])

    input_qparams = linear_node.meta["input_qparams"][0]
    output_qparams = linear_node.meta["output_qparams"][0]
    quantized_input = (
        torch.round(inputs[0] / input_qparams.scale) + input_qparams.zp
    ).clamp(input_qparams.qmin, input_qparams.qmax)

    if is_packed:
        input_offset, output_offset, multiplier, shift = linear_node.args[4:8]
        activation_max, activation_min = linear_node.args[8:10]
        filter_offset = 0
    else:
        input_offset, filter_offset, output_offset = linear_node.args[4:7]
        multiplier = linear_node.args[7]
        shift = linear_node.args[8]
        activation_max, activation_min = linear_node.args[9:11]

    bias_node = linear_node.args[2]
    bias = get_param_tensor(program, bias_node) if bias_node is not None else None
    accumulators = (quantized_input.to(torch.int64) + input_offset) @ (
        weights.to(torch.int64) + filter_offset
    ).T
    if bias is not None:
        accumulators += bias.to(torch.int64)

    quantized_output = (
        requantize_cmsis(accumulators, multiplier, shift) + output_offset
    ).clamp(activation_min, activation_max)
    return (
        quantized_output.to(torch.float32) - output_qparams.zp
    ) * output_qparams.scale


def _run_case(
    in_features: int,
    out_features: int,
    *,
    qmin: int,
    qmax: int,
    target_config: CortexMTargetConfig,
    output_dir: Path,
    execute_target: bool,
) -> dict[str, object]:
    torch.manual_seed(0)
    model = Linear(in_features, out_features).eval()
    inputs = (torch.linspace(-0.5, 0.5, 2 * in_features).reshape(2, in_features),)
    tester = CortexMTester(model, inputs, target_config=target_config)
    quantizer = CortexMQuantizer().set_node_target(
        torch.ops.aten.linear.default, _config(qmin, qmax)
    )
    tester.quantize(Quantize(quantizer)).export().to_edge().run_passes()

    program = tester.get_artifact(StageType.RUN_PASSES).exported_program()
    [linear_node] = [
        node for node in program.graph.nodes if "quantized_linear" in str(node.target)
    ]
    is_packed = "quantized_linear_s4" in str(linear_node.target)
    weight_tensor = get_param_tensor(program, linear_node.args[1])
    if weight_tensor is None:
        raise RuntimeError("Could not retrieve lowered linear weights")

    output_dir.mkdir(parents=True, exist_ok=True)
    pte_path = output_dir / (
        f"linear_in{in_features}_out{out_features}_w{qmax - qmin + 1}.pte"
    )
    tester.to_executorch().serialize()
    pte = tester.get_artifact(StageType.SERIALIZE)
    pte_path.write_bytes(pte)

    quantized_reference = _integer_linear_reference(program, linear_node, inputs)
    quantization_error = _max_abs_difference(model(*inputs), quantized_reference)
    target_error = None
    if execute_target:
        target_output = tester.stages[StageType.SERIALIZE].run_artifact(inputs)
        target_error = _max_abs_difference(target_output, quantized_reference)

    return {
        "in_features": in_features,
        "out_features": out_features,
        "fallback_to_int8": not is_packed,
        "unpacked_weight_bytes": in_features * out_features,
        "actual_packed_weight_bytes": int(weight_tensor.numel()) if is_packed else None,
        "serialized_pte_bytes": len(pte),
        "quantization_max_abs_output_difference": quantization_error,
        "target_vs_python_reference_max_abs_output_difference": target_error,
        "scratch_memory_bytes": 0,
        "target_cycles": None,
        "pte_path": str(pte_path),
    }


def main() -> None:
    """Export benchmark cases and print storage and output-error metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("w4a8-benchmark"))
    parser.add_argument(
        "--cpu",
        choices=("m55", "m4", "m0plus"),
        default="m55",
        help="Target used for lowering and optional FVP execution.",
    )
    parser.add_argument(
        "--execute-target",
        action="store_true",
        help="Run serialized models on FVP; requires the configured runner.",
    )
    args = parser.parse_args()

    cpu = {"m55": CortexM.M55, "m4": CortexM.M4, "m0plus": CortexM.M0PLUS}[args.cpu]
    target_config = CortexMTargetConfig(cpu=cpu)
    dimensions = [
        (64, 64),
        (128, 128),
        (256, 128),
        (512, 256),
        (37, 13),
        (61, 37),
    ]
    results = [
        _run_case(
            in_features,
            out_features,
            qmin=-8,
            qmax=7,
            target_config=target_config,
            output_dir=args.output_dir,
            execute_target=args.execute_target,
        )
        for in_features, out_features in dimensions
    ]
    results.append(
        _run_case(
            64,
            64,
            qmin=-16,
            qmax=15,
            target_config=target_config,
            output_dir=args.output_dir,
            execute_target=args.execute_target,
        )
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
