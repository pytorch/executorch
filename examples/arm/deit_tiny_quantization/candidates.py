# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Map measured graph errors to DeiT transformer regions for FP32 experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from executorch.backends.arm.vgf.quantization_assessment import (
    VgfGraphQuantizationAssessment,
    VgfModuleQuantizationAssessment,
)


@dataclass(frozen=True)
class Candidate:
    module_fqn: str
    assessment_fqn: str
    local_snr_db: float
    local_mse: float
    local_cosine: float


def _worst_assessment_under_prefix(
    assessment: VgfGraphQuantizationAssessment,
    module_fqn: str,
) -> tuple[str, VgfModuleQuantizationAssessment] | None:
    matches = [
        (fqn, value)
        for fqn, value in assessment.modules.items()
        if fqn == module_fqn or fqn.startswith(module_fqn + ".")
    ]
    if not matches:
        return None
    return min(
        matches,
        key=lambda item: (
            math.inf if math.isnan(item[1].metrics.snr_db) else item[1].metrics.snr_db,
            item[0],
        ),
    )


def _nearest_eager_module(
    assessment_fqn: str,
    eager_module_names: set[str],
) -> str | None:
    candidate = assessment_fqn
    while candidate:
        if candidate in eager_module_names:
            return candidate
        if "." not in candidate:
            break
        candidate = candidate.rsplit(".", 1)[0]
    return None


def _semantic_intervention_fqn(
    assessment_fqn: str,
    eager_module_names: set[str],
    *,
    granularity: str,
) -> str | None:
    nearest = _nearest_eager_module(assessment_fqn, eager_module_names)
    if nearest is None:
        return None
    if granularity == "leaf":
        return nearest

    parts = nearest.split(".")
    if len(parts) >= 2 and parts[0] == "blocks" and parts[1].isdigit():
        block = ".".join(parts[:2])
        if granularity == "block":
            return block if block in eager_module_names else nearest
        if granularity == "subblock" and len(parts) >= 3:
            semantic = ".".join(parts[:3])
            if semantic in eager_module_names:
                return semantic
    return nearest


def _is_bad_standalone_candidate(model: torch.nn.Module, module_fqn: str) -> bool:
    module = dict(model.named_modules()).get(module_fqn)
    return isinstance(module, (torch.nn.Dropout, torch.nn.Identity))


def select_candidates(
    model: torch.nn.Module,
    assessment: VgfGraphQuantizationAssessment,
    *,
    explicit_modules: Sequence[str],
    limit: int,
    granularity: str,
) -> list[Candidate]:
    eager_module_names = set(dict(model.named_modules()))

    if explicit_modules:
        result: list[Candidate] = []
        for module_fqn in explicit_modules:
            if module_fqn not in eager_module_names:
                raise ValueError(f"Unknown eager module FQN: {module_fqn}")
            selected = _worst_assessment_under_prefix(assessment, module_fqn)
            if selected is None:
                raise ValueError(
                    f"No quantization assessment entry found under {module_fqn}."
                )
            assessment_fqn, value = selected
            result.append(
                Candidate(
                    module_fqn=module_fqn,
                    assessment_fqn=assessment_fqn,
                    local_snr_db=value.metrics.snr_db,
                    local_mse=value.metrics.mse,
                    local_cosine=value.metrics.cosine_similarity,
                )
            )
        return result

    ranked = sorted(
        assessment.modules.items(),
        key=lambda item: (
            math.inf if math.isnan(item[1].metrics.snr_db) else item[1].metrics.snr_db,
            item[0],
        ),
    )

    result = []
    seen: set[str] = set()
    for assessment_fqn, value in ranked:
        if value.precision not in ("INT8", "MIXED"):
            continue
        source = _semantic_intervention_fqn(
            assessment_fqn,
            eager_module_names,
            granularity=granularity,
        )
        if source is None or source in seen:
            continue
        if _is_bad_standalone_candidate(model, source):
            continue
        seen.add(source)

        # The candidate is the semantic intervention region, while local metrics
        # retain the worst observed assessment point under that region.
        selected = _worst_assessment_under_prefix(assessment, source)
        if selected is None:
            continue
        selected_fqn, selected_value = selected
        result.append(
            Candidate(
                module_fqn=source,
                assessment_fqn=selected_fqn,
                local_snr_db=selected_value.metrics.snr_db,
                local_mse=selected_value.metrics.mse,
                local_cosine=selected_value.metrics.cosine_similarity,
            )
        )
        if len(result) >= limit:
            break

    if not result:
        raise RuntimeError("No INT8/MIXED sensitivity candidates were found.")
    return result
