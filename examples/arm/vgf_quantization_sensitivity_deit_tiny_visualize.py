# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Visualize DeiT-Tiny FP32-vs-INT8 quantization error in Model Explorer.

Run this example from the ExecuTorch repository root::

    python -m examples.arm.vgf_quantization_sensitivity_deit_tiny_visualize \
        --imagenet-dir ~/datasets/imagenet-small

Both examples share the DeiT-Tiny model, preprocessing, ImageNet streaming,
export, and PT2E quantization helpers. This example calibrates the INT8 graph on the train
split and runs graph-wide FP32-vs-INT8 assessment on a small validation subset.
The result is opened in Model Explorer with MSE, SNR, and saturation overlays.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize DeiT-Tiny FP32-vs-INT8 quantization error in Model Explorer."
        )
    )
    parser.add_argument(
        "--imagenet-dir",
        type=Path,
        default=Path.home() / "datasets" / "imagenet-small",
        help=(
            "Directory containing local timm/imagenet-1k-wds TAR shards. "
            "Defaults to ~/datasets/imagenet-small."
        ),
    )
    parser.add_argument(
        "--dataset-name",
        default="timm/imagenet-1k-wds",
        help="Hugging Face dataset name used by the DeiT-Tiny demo.",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=256,
        help="Number of ImageNet train samples used for PT2E calibration.",
    )
    parser.add_argument(
        "--assessment-samples",
        type=int,
        default=16,
        help=(
            "Number of validation samples used for graph-wide error assessment. "
            "Keep this small because intermediate activations are captured."
        ),
    )
    parser.add_argument(
        "--calibration-seed",
        type=int,
        default=0,
        help="Bounded-shuffle seed for calibration samples.",
    )
    parser.add_argument(
        "--assessment-seed",
        type=int,
        default=1,
        help="Bounded-shuffle seed for graph-assessment samples.",
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=512,
        help="Shuffle buffer used by the streamed/local WebDataset reader.",
    )
    parser.add_argument(
        "--no-open-in-browser",
        action="store_true",
        help="Start Model Explorer without automatically opening a browser tab.",
    )
    parser.add_argument(
        "--no-reuse-server",
        action="store_true",
        help="Do not ask Model Explorer to reuse an already-running server.",
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.calibration_samples <= 0:
        raise ValueError("--calibration-samples must be positive")
    if args.assessment_samples <= 0:
        raise ValueError("--assessment-samples must be positive")
    if args.shuffle_buffer <= 0:
        raise ValueError("--shuffle-buffer must be positive")
    if not args.imagenet_dir.expanduser().is_dir():
        raise RuntimeError(
            f"ImageNet directory does not exist: {args.imagenet_dir.expanduser()}"
        )


def main() -> None:
    args = _parse_args()
    _validate_args(args)

    if TYPE_CHECKING or __package__:
        from .deit_tiny_quantization.workflow import run_visualization
    else:  # Support direct execution from the examples/arm directory.
        from deit_tiny_quantization.workflow import run_visualization

    run_visualization(args)


if __name__ == "__main__":
    main()
