# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare DeiT-Tiny and build PT2E graphs for one calibrated experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import timm  # type: ignore[import-untyped]
import torch
from executorch.backends.arm.quantizer import (
    get_symmetric_quantization_config,
    VgfQuantizer,
)
from executorch.backends.arm.vgf import VgfCompileSpec
from timm.data import (  # type: ignore[import-untyped]
    create_transform,
    resolve_model_data_config,
)
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from .imagenet import ImageNetSource, LabeledSample


@dataclass
class DeiTTinyExperiment:
    """The pretrained model and the exact samples used for every graph rebuild."""

    model: torch.nn.Module
    data_config: dict[str, Any]
    calibration_samples: list[LabeledSample]
    assessment_samples: list[LabeledSample]

    @classmethod
    def load(
        cls,
        source: ImageNetSource,
        *,
        calibration_split: str,
        calibration_count: int,
        calibration_seed: int,
        assessment_split: str,
        assessment_count: int,
        assessment_seed: int,
    ) -> DeiTTinyExperiment:
        print("Loading pretrained DeiT-Tiny ...")
        model = timm.models.deit.deit_tiny_patch16_224(pretrained=True).eval()
        data_config = dict(resolve_model_data_config(model))
        transform = create_transform(**data_config, is_training=False)
        calibration = source.read(
            calibration_split,
            calibration_count,
            transform,
            seed=calibration_seed,
            description="calibration",
        )
        assessment = source.read(
            assessment_split,
            assessment_count,
            transform,
            seed=assessment_seed,
            description="assessment",
        )
        return cls(model, data_config, calibration, assessment)

    @property
    def assessment_inputs(self) -> list[torch.Tensor]:
        return [sample.image for sample in self.assessment_samples]

    def export_fp32(self) -> torch.export.ExportedProgram:
        return torch.export.export(self.model, (self.calibration_samples[0].image,))

    def quantize(self, float_module_fqns: Sequence[str] = ()) -> torch.fx.GraphModule:
        graph_module = self.export_fp32().module(check_guards=False)
        quantizer = VgfQuantizer(VgfCompileSpec("TOSA-1.0+INT"))
        quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))
        for module_fqn in float_module_fqns:
            quantizer.set_module_name(module_fqn, None)

        prepared = prepare_pt2e(graph_module, quantizer)
        with torch.no_grad():
            for index, sample in enumerate(self.calibration_samples, start=1):
                prepared(sample.image)
                if index % 64 == 0:
                    print(f"    calibrated {index}/{len(self.calibration_samples)}")
        return convert_pt2e(prepared)
