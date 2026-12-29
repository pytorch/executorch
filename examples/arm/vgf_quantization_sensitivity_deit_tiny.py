# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run DeiT-Tiny VGF quantization sensitivity on ImageNet-1K.

The preferred mode reads a small set of local ImageNet WebDataset TAR shards.
This avoids repeated network reads during expensive PTQ/sensitivity rebuilds.
Hugging Face streaming remains available as a fallback when --imagenet-dir is
not provided.

* calibration samples come from ImageNet train shards;
* assessment samples come from separate ImageNet validation shards;
* graph-wide intermediate capture uses a small bounded assessment subset;
* the full assessment set is still used for logits and ImageNet accuracy;
* only the requested samples are materialized in RAM;
* local TAR shards are consumed directly and do not need to be extracted;
* preprocessing is taken from the pretrained timm model configuration;
* the report includes FP32 and INT8 top-1 accuracy against ImageNet labels;
* automatic sensitivity candidates are semantic transformer regions instead of
  dropout/activation aliases of the same tensor boundary.

The goal is to distinguish three questions:

1. Where is FP32-vs-INT8 error visible?             (local assessment)
2. Which FP32 fallback repairs final logits?        (sensitivity/rescue)
3. Does that rescue improve classification quality? (ImageNet top-1)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run VGF quantization assessment and counterfactual sensitivity "
            "analysis on pretrained DeiT-Tiny using local ImageNet WebDataset "
            "TAR shards or Hugging Face streaming."
        )
    )
    parser.add_argument(
        "--imagenet-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing downloaded timm/imagenet-1k-wds TAR shards. "
            "When set, calibration and assessment are completely local and "
            "--hf-dataset is used only as report metadata."
        ),
    )
    parser.add_argument(
        "--hf-dataset",
        default="timm/imagenet-1k-wds",
        help=(
            "Hugging Face ImageNet-1K dataset to stream when --imagenet-dir "
            "is not supplied."
        ),
    )
    parser.add_argument(
        "--hf-revision",
        default=None,
        help=(
            "Full 40-character commit SHA of the Hugging Face dataset. "
            "Required for remote streaming; ignored with --imagenet-dir."
        ),
    )
    parser.add_argument(
        "--calibration-split",
        default="train",
        help="Dataset split used for PTQ calibration.",
    )
    parser.add_argument(
        "--assessment-split",
        default="validation",
        help="Separate labeled split used for assessment/accuracy.",
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=512,
        help="Bounded streaming shuffle buffer; does not materialize the full split.",
    )
    parser.add_argument("--calibration-samples", type=int, default=128)
    parser.add_argument("--assessment-samples", type=int, default=256)
    parser.add_argument(
        "--graph-assessment-samples",
        type=int,
        default=16,
        help=(
            "Number of validation images used for graph-wide intermediate "
            "capture. Keep this small because the current assessment API "
            "retains captured FP32/INT8 intermediates until metrics are "
            "finalized. The full --assessment-samples set is still used "
            "for final logits and ImageNet accuracy."
        ),
    )
    parser.add_argument("--calibration-seed", type=int, default=0)
    parser.add_argument("--assessment-seed", type=int, default=1)
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=6,
        help="Number of unique semantic intervention regions to test.",
    )
    parser.add_argument(
        "--candidate-granularity",
        choices=("leaf", "subblock", "block"),
        default="subblock",
        help=(
            "Map bad assessment points to intervention regions. 'subblock' "
            "maps MLP/dropout/GELU aliases to blocks.N.mlp and attention "
            "leaves to blocks.N.attn."
        ),
    )
    parser.add_argument(
        "--module",
        action="append",
        default=[],
        help=(
            "Explicit eager module FQN to keep FP32. Repeat for multiple "
            "independent experiments. Overrides automatic candidate selection."
        ),
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Measure FP32/INT8 ImageNet baseline and skip sensitivity rebuilds.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path("deit_tiny_imagenet_vgf_sensitivity.json"),
    )
    args = parser.parse_args()

    if args.calibration_samples <= 0 or args.assessment_samples <= 0:
        raise ValueError("sample counts must be positive")
    if args.graph_assessment_samples <= 0:
        raise ValueError("--graph-assessment-samples must be positive")
    if args.candidate_limit <= 0:
        raise ValueError("--candidate-limit must be positive")

    if TYPE_CHECKING or __package__:
        from .deit_tiny_quantization.workflow import run_sensitivity
    else:  # Support direct execution from the examples/arm directory.
        from deit_tiny_quantization.workflow import run_sensitivity

    run_sensitivity(args)


if __name__ == "__main__":
    main()
