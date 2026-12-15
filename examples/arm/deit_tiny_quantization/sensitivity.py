# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Measure ImageNet baselines and independent FP32 fallback experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from executorch.backends.arm.vgf.quantization_assessment import (
    VgfGraphQuantizationAssessment,
)
from executorch.backends.arm.vgf.quantization_quality import (
    compute_vgf_quantization_metrics,
    VgfQuantizationMetrics,
)
from executorch.backends.arm.vgf.quantization_sensitivity import (
    analyze_vgf_quantization_sensitivity,
)

from .candidates import Candidate
from .experiment import DeiTTinyExperiment


@dataclass(frozen=True)
class SensitivityResult:
    candidate: Candidate
    intervention_verified: bool
    baseline_qdq_input_edges: int
    mixed_qdq_input_edges: int
    final_snr_db: float
    snr_rescue_db: float
    final_mse: float
    mse_reduction_percent: float
    final_cosine: float
    cosine_delta: float
    top1_agreement: float
    top1_agreement_delta: float
    top1_accuracy: float
    top1_accuracy_delta: float
    max_output_change: float


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        output = next((item for item in output if isinstance(item, torch.Tensor)), None)
    if not isinstance(output, torch.Tensor):
        raise TypeError("Expected a tensor of ImageNet logits.")
    if output.ndim != 2 or output.shape[1] != 1000:
        raise ValueError(
            f"Expected ImageNet logits [N, 1000], got {tuple(output.shape)}."
        )
    return output


def _collect_logits(
    model: torch.nn.Module,
    inputs: Sequence[torch.Tensor],
) -> torch.Tensor:
    values: list[torch.Tensor] = []
    with torch.no_grad():
        for sample in inputs:
            logits = _extract_logits(model(sample))
            values.append(logits.detach().cpu())
    return torch.cat(values, dim=0)


def _classification_metrics(
    labels: torch.Tensor,
    reference: torch.Tensor,
    baseline: torch.Tensor,
    measured: torch.Tensor,
) -> dict[str, float]:
    # The shared analyzer concatenates flattened outputs in sample order.
    shape = (labels.numel(), 1000)
    reference_classes = reference.reshape(shape).argmax(dim=1)
    measured_classes = measured.reshape(shape).argmax(dim=1)
    return {
        "fp32_top1": float((reference_classes == labels).float().mean().item()),
        "top1_accuracy": float((measured_classes == labels).float().mean().item()),
        "top1_agreement": float(
            (measured_classes == reference_classes).float().mean().item()
        ),
        "max_output_change": float((measured - baseline).abs().max().item()),
    }


@dataclass(frozen=True)
class Baseline:
    metrics: VgfQuantizationMetrics
    top1_agreement: float
    fp32_top1: float
    int8_top1: float

    @classmethod
    def from_metrics(
        cls, metrics: VgfQuantizationMetrics, task: Mapping[str, float]
    ) -> Baseline:
        return cls(
            metrics, task["top1_agreement"], task["fp32_top1"], task["top1_accuracy"]
        )

    @classmethod
    def measure(
        cls,
        reference_model: torch.nn.Module,
        quantized_model: torch.nn.Module,
        inputs: Sequence[torch.Tensor],
        labels: torch.Tensor,
    ) -> Baseline:
        fp32 = _collect_logits(reference_model, inputs)
        int8 = _collect_logits(quantized_model, inputs)
        return cls.from_metrics(
            compute_vgf_quantization_metrics(fp32, int8),
            _classification_metrics(labels, fp32, int8, int8),
        )


def measure_candidates(
    experiment: DeiTTinyExperiment,
    *,
    exported: torch.export.ExportedProgram,
    quantized: torch.fx.GraphModule,
    assessment: VgfGraphQuantizationAssessment,
    inputs: Sequence[torch.Tensor],
    graph_inputs: Sequence[torch.Tensor],
    labels: torch.Tensor,
    candidates: Sequence[Candidate],
) -> tuple[Baseline, list[SensitivityResult]]:
    candidates_by_name = {candidate.module_fqn: candidate for candidate in candidates}

    def build_mixed(module_fqn: str) -> torch.fx.GraphModule:
        print(f"Keeping {module_fqn} in FP32 ...")
        return experiment.quantize((module_fqn,))

    report = analyze_vgf_quantization_sensitivity(
        source_model=experiment.model,
        fp32_model=exported,
        baseline_quantized_model=quantized,
        baseline_assessment=assessment,
        representative_inputs=inputs,
        graph_assessment_inputs=graph_inputs,
        build_mixed_quantized_model=build_mixed,
        candidate_module_fqns=tuple(candidates_by_name),
        output_selector=_extract_logits,
        task_metric_fn=lambda ref, base, mixed: _classification_metrics(
            labels, ref, base, mixed
        ),
    )
    baseline = Baseline.from_metrics(
        report.baseline_final_metrics, report.baseline_task_metrics
    )
    results = []
    for item in report.interventions:
        task = item.task_metrics
        results.append(
            SensitivityResult(
                candidate=candidates_by_name[item.candidate.module_fqn],
                intervention_verified=item.intervention_verified,
                baseline_qdq_input_edges=item.baseline_qdq_input_edges,
                mixed_qdq_input_edges=item.mixed_qdq_input_edges,
                final_snr_db=item.final_metrics.snr_db,
                snr_rescue_db=item.snr_rescue_db,
                final_mse=item.final_metrics.mse,
                mse_reduction_percent=100.0 * item.mse_reduction_ratio,
                final_cosine=item.final_metrics.cosine_similarity,
                cosine_delta=item.cosine_delta,
                top1_agreement=task["top1_agreement"],
                top1_agreement_delta=task["top1_agreement"] - baseline.top1_agreement,
                top1_accuracy=task["top1_accuracy"],
                top1_accuracy_delta=task["top1_accuracy"] - baseline.int8_top1,
                max_output_change=task["max_output_change"],
            )
        )
    results.sort(
        key=lambda value: (
            not value.intervention_verified,
            -value.top1_accuracy_delta,
            -value.snr_rescue_db,
            value.candidate.module_fqn,
        )
    )
    return baseline, results
