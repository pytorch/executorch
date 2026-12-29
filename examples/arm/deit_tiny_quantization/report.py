# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Format rankings and serialize the DeiT-Tiny sensitivity report."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from executorch.backends.arm.vgf.quantization_assessment import (
    VgfGraphQuantizationAssessment,
)

from .candidates import Candidate
from .experiment import DeiTTinyExperiment
from .imagenet import ImageNetSource
from .sensitivity import Baseline, SensitivityResult


def print_baseline(baseline: Baseline) -> None:
    fp32_top1 = baseline.fp32_top1
    int8_top1 = baseline.int8_top1
    metrics = baseline.metrics
    print("\n" + "=" * 88)
    print("DeiT-Tiny ImageNet baseline")
    print("=" * 88)
    print(f"  FP32 top-1 accuracy     : {100.0 * fp32_top1:.2f}%")
    print(f"  INT8 top-1 accuracy     : {100.0 * int8_top1:.2f}%")
    print(f"  INT8 accuracy delta     : {100.0 * (int8_top1 - fp32_top1):+.2f} pp")
    print(f"  FP32-vs-INT8 logit SNR  : {metrics.snr_db:.3f} dB")
    print(f"  logit cosine            : {metrics.cosine_similarity:.6f}")
    print(f"  INT8/FP32 top-1 agree   : {100.0 * baseline.top1_agreement:.2f}%")


def print_local_ranking(candidates: Sequence[Candidate]) -> None:
    print("\n" + "=" * 118)
    print("Assessment ranking mapped to semantic intervention regions")
    print("=" * 118)
    print(
        f"{'rank':>4}  {'intervention region':<46} "
        f"{'worst assessment point':<42} {'SNR':>9}"
    )
    print("-" * 118)
    for rank, candidate in enumerate(
        sorted(candidates, key=lambda value: (value.local_snr_db, value.module_fqn)),
        start=1,
    ):
        print(
            f"{rank:>4}  {candidate.module_fqn:<46} "
            f"{candidate.assessment_fqn:<42} {candidate.local_snr_db:>9.3f}"
        )


def print_sensitivity_ranking(
    candidates: Sequence[Candidate],
    results: Sequence[SensitivityResult],
) -> None:
    local_order = {
        candidate.module_fqn: rank
        for rank, candidate in enumerate(
            sorted(
                candidates, key=lambda value: (value.local_snr_db, value.module_fqn)
            ),
            start=1,
        )
    }

    print("\n" + "=" * 156)
    print(
        "Sensitivity ranking: FP32 fallback measured at final logits and ImageNet top-1"
    )
    print("=" * 156)
    print(
        f"{'rank':>4} {'local':>5}  {'module':<46} {'local SNR':>10} "
        f"{'rescue dB':>10} {'MSE red.':>10} {'top1 delta':>11} "
        f"{'agree delta':>12} {'verified':>9} {'logits changed':>14}"
    )
    print("-" * 156)
    verified = [result for result in results if result.intervention_verified]
    for rank, result in enumerate(results, start=1):
        rank_text = str(rank) if result.intervention_verified else "-"
        graph_changed = "yes" if result.intervention_verified else "no"
        changed = "yes" if result.max_output_change > 1.0e-12 else "NO"
        print(
            f"{rank_text:>4} {local_order[result.candidate.module_fqn]:>5}  "
            f"{result.candidate.module_fqn:<46} "
            f"{result.candidate.local_snr_db:>10.3f} "
            f"{result.snr_rescue_db:>+10.3f} "
            f"{result.mse_reduction_percent:>+9.2f}% "
            f"{100.0 * result.top1_accuracy_delta:>+10.2f}pp "
            f"{100.0 * result.top1_agreement_delta:>+11.2f}pp "
            f"{graph_changed:>9} {changed:>14}"
        )

    if not verified:
        print("\nNo requested module had a verified graph change.")
        return

    best = verified[0]
    if best.top1_accuracy_delta <= 0:
        print("\nNo verified FP32 fallback improved ImageNet top-1 accuracy.")
        return
    print(
        f"\nBest verified top-1 improvement: {best.candidate.module_fqn} "
        f"({100.0 * best.top1_accuracy_delta:+.2f} pp)."
    )


def _sanitize_json_numbers(value: Any) -> Any:
    """Convert NaN and +/-Infinity to JSON null, including nested metrics."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _sanitize_json_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_numbers(item) for item in value]
    return value


def write_report(
    path: Path,
    *,
    source: ImageNetSource,
    calibration_split: str,
    assessment_split: str,
    experiment: DeiTTinyExperiment,
    assessment: VgfGraphQuantizationAssessment | None,
    graph_assessment_count: int,
    baseline: Baseline,
    results: Sequence[SensitivityResult],
) -> None:
    data_config = experiment.data_config
    calibration_samples = experiment.calibration_samples
    assessment_samples = experiment.assessment_samples
    imagenet_dir = source.imagenet_dir
    safe_data_config: dict[str, Any] = {}
    for key, value in data_config.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe_data_config[key] = value
        elif isinstance(value, (tuple, list)):
            safe_data_config[key] = list(value)
        else:
            safe_data_config[key] = str(value)

    payload = {
        "dataset": {
            "name": "ImageNet-1k",
            "source": (
                "local ImageNet WebDataset shards"
                if imagenet_dir is not None
                else "Hugging Face streamed WebDataset"
            ),
            "dataset_name": source.dataset_name,
            "hf_revision": source.hf_revision if imagenet_dir is None else None,
            "imagenet_dir": (
                str(imagenet_dir.expanduser().resolve())
                if imagenet_dir is not None
                else None
            ),
            "calibration_split": calibration_split,
            "assessment_split": assessment_split,
            "pretrained_data_config": safe_data_config,
            "calibration_count": len(calibration_samples),
            "calibration_sample_ids": [x.sample_id for x in calibration_samples],
            "assessment_count": len(assessment_samples),
            "assessment_sample_ids": [x.sample_id for x in assessment_samples],
            "graph_assessment_count": graph_assessment_count,
            "graph_assessment_sample_ids": [
                x.sample_id for x in assessment_samples[:graph_assessment_count]
            ],
        },
        "baseline_assessment": (
            assessment.to_dict(
                include_metadata=True,
                sort_by_quality=True,
            )
            if assessment is not None
            else {}
        ),
        "baseline_final": {
            "snr_db": baseline.metrics.snr_db,
            "mse": baseline.metrics.mse,
            "cosine": baseline.metrics.cosine_similarity,
            "top1_agreement": baseline.top1_agreement,
            "fp32_top1_accuracy": baseline.fp32_top1,
            "int8_top1_accuracy": baseline.int8_top1,
            "int8_top1_accuracy_delta": baseline.int8_top1 - baseline.fp32_top1,
        },
        "sensitivity": [
            {
                "module_fqn": result.candidate.module_fqn,
                "intervention_verified": result.intervention_verified,
                "baseline_qdq_input_edges": result.baseline_qdq_input_edges,
                "mixed_qdq_input_edges": result.mixed_qdq_input_edges,
                "assessment_fqn": result.candidate.assessment_fqn,
                "local_snr_db": result.candidate.local_snr_db,
                "local_mse": result.candidate.local_mse,
                "local_cosine": result.candidate.local_cosine,
                "final_snr_db": result.final_snr_db,
                "snr_rescue_db": result.snr_rescue_db,
                "final_mse": result.final_mse,
                "mse_reduction_percent": result.mse_reduction_percent,
                "final_cosine": result.final_cosine,
                "cosine_delta": result.cosine_delta,
                "top1_agreement": result.top1_agreement,
                "top1_agreement_delta": result.top1_agreement_delta,
                "top1_accuracy": result.top1_accuracy,
                "top1_accuracy_delta": result.top1_accuracy_delta,
                "max_output_change": result.max_output_change,
            }
            for result in results
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json_numbers(payload), indent=2, allow_nan=False) + "\n"
    )
    print(f"\nReport: {path}")
