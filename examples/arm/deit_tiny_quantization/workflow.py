# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run the sensitivity report or visualize its graph assessment in Model Explorer."""

from __future__ import annotations

import argparse
import gc

import torch
from executorch.backends.arm.vgf.quantization_assessment import (
    assess_vgf_quantization_across_graph,
)

from .candidates import select_candidates
from .experiment import DeiTTinyExperiment
from .imagenet import ImageNetSource
from .report import (
    print_baseline,
    print_local_ranking,
    print_sensitivity_ranking,
    write_report,
)
from .sensitivity import Baseline, measure_candidates, SensitivityResult


def _load_experiment(
    source: ImageNetSource,
    args: argparse.Namespace,
    *,
    calibration_split: str,
    assessment_split: str,
) -> DeiTTinyExperiment:
    return DeiTTinyExperiment.load(
        source,
        calibration_split=calibration_split,
        calibration_count=args.calibration_samples,
        calibration_seed=args.calibration_seed,
        assessment_split=assessment_split,
        assessment_count=args.assessment_samples,
        assessment_seed=args.assessment_seed,
    )


def run_sensitivity(args: argparse.Namespace) -> None:
    source = ImageNetSource(
        args.hf_dataset, args.imagenet_dir, args.hf_revision, args.shuffle_buffer
    )
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    experiment = _load_experiment(
        source,
        args,
        calibration_split=args.calibration_split,
        assessment_split=args.assessment_split,
    )
    print("Pretrained data config:")
    for key in ("input_size", "interpolation", "mean", "std", "crop_pct"):
        if key in experiment.data_config:
            print(f"  {key}: {experiment.data_config[key]}")

    exported = experiment.export_fp32()
    print("Building all-INT8 PT2E baseline ...")
    quantized = experiment.quantize()
    inputs = experiment.assessment_inputs
    labels = torch.tensor(
        [sample.label for sample in experiment.assessment_samples], dtype=torch.int64
    )
    assessment = None
    graph_count = 0
    results: list[SensitivityResult] = []
    if args.baseline_only:
        baseline = Baseline.measure(exported.module(), quantized, inputs, labels)
        print_baseline(baseline)
        print("\nSkipping graph-wide local assessment in --baseline-only mode.")
    else:
        graph_count = min(args.graph_assessment_samples, len(inputs))
        print(
            f"\nAssessing local quantization error using {graph_count}/{len(inputs)} "
            "validation samples ..."
        )
        graph_inputs = inputs[:graph_count]
        gc.collect()
        assessment = assess_vgf_quantization_across_graph(
            exported, quantized, graph_inputs, strict=False
        )
        gc.collect()
        candidates = select_candidates(
            experiment.model,
            assessment,
            explicit_modules=args.module,
            limit=args.candidate_limit,
            granularity=args.candidate_granularity,
        )
        print_local_ranking(candidates)
        baseline, results = measure_candidates(
            experiment,
            exported=exported,
            quantized=quantized,
            assessment=assessment,
            inputs=inputs,
            graph_inputs=graph_inputs,
            labels=labels,
            candidates=candidates,
        )
        print_baseline(baseline)
        print_sensitivity_ranking(candidates, results)

    write_report(
        args.report_json,
        source=source,
        calibration_split=args.calibration_split,
        assessment_split=args.assessment_split,
        experiment=experiment,
        assessment=assessment,
        graph_assessment_count=graph_count,
        baseline=baseline,
        results=results,
    )


def run_visualization(args: argparse.Namespace) -> None:
    from executorch.backends.arm.vgf.quantization_visualization import (
        visualize_vgf_quantization_assessment,
    )

    source = ImageNetSource(
        args.dataset_name,
        args.imagenet_dir.expanduser().resolve(),
        None,
        args.shuffle_buffer,
    )
    torch.manual_seed(args.calibration_seed)
    torch.set_grad_enabled(False)
    experiment = _load_experiment(
        source, args, calibration_split="train", assessment_split="validation"
    )
    print("\nExporting FP32 graph ...")
    exported = experiment.export_fp32()
    print("\nBuilding and calibrating all-INT8 PT2E graph ...")
    quantized = experiment.quantize()
    inputs = experiment.assessment_inputs
    print(
        f"\nAssessing graph-wide FP32-vs-INT8 error on {len(inputs)} validation samples ..."
    )
    assessment = assess_vgf_quantization_across_graph(
        exported, quantized, inputs, strict=False
    )
    print("\nLaunching Model Explorer ...")
    print("  Select node data: SNR (dB), Error (MSE), or Saturation (%).")
    print("  For LayerNorm analysis, inspect blocks.N.norm1, blocks.N.norm2, and norm.")
    visualize_vgf_quantization_assessment(
        exported,
        assessment,
        no_open_in_browser=args.no_open_in_browser,
        reuse_server=not args.no_reuse_server,
    )
