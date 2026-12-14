#!/usr/bin/env python3
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Measure Practical-RIFE PTQ and QAT accuracy on real frame triples.

The script is intended as a small handover flow for comparing eager FP32,
PTQ, and QAT PT2E models before generating VGF artifacts. The expected
triple order is:

* first frame: model input 0
* third frame: model input 1
* middle frame: quality target

By default the fixed input shape is 768x384.
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
import logging
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image  # type: ignore[import-untyped]
from torch.export import export
from torchao.quantization.pt2e import (
    move_exported_model_to_eval,
    move_exported_model_to_train,
)
from torchao.quantization.pt2e.fake_quantize import (
    disable_fake_quant,
    disable_observer,
    enable_fake_quant,
    FakeQuantize,
)
from torchao.quantization.pt2e.learnable_fake_quantize import LearnableFakeQuantize
from torchao.quantization.pt2e.observer import HistogramObserver
from torchao.quantization.pt2e.quantize_pt2e import (
    convert_pt2e,
    prepare_pt2e,
    prepare_qat_pt2e,
)

from torchao.quantization.pt2e.quantizer import QuantizationSpec

EXECUTORCH_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(EXECUTORCH_ROOT))

from examples.arm.QAT_example.pruning import TwoOfFourPruner  # noqa: E402
from examples.arm.QAT_example.rife_vgf import (  # noqa: E402
    configure_rife_vgf,
    configure_rife_vgf_quantizer,
)
from examples.arm.QAT_example.rife_vgf.precision import (  # noqa: E402
    floating_tail,
    FullRangeImageQuantizer,
    RifePrecisionModel,
)
from executorch.backends.arm.quantizer import (  # noqa: E402
    get_uint8_io_quantization_config,
    get_vgf_snorm_quantization_config,
    VgfQuantizer,
)
from executorch.backends.arm.quantizer.quantization_config import (  # noqa: E402
    QuantizationConfig,
)
from executorch.backends.arm.vgf import VgfCompileSpec, VgfPartitioner  # noqa: E402
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower  # noqa: E402
from executorch.exir.passes.quantize_io_pass import (  # noqa: E402
    quantize_input,
    quantize_output,
)
from executorch.extension.export_util.utils import save_pte_program  # noqa: E402

DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 384
RIFE_SHAPE_ALIGNMENT = 64
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


@dataclass(frozen=True)
class FrameTriple:
    name: str
    input0: Path | None
    input1: Path | None
    target: Path | None
    synthetic: bool = False


@dataclass(frozen=True)
class QuantizedModel:
    model: torch.nn.Module
    coverage: dict[str, Any]


@dataclass(frozen=True)
class ExportedArtifact:
    name: str
    artifact_dir: Path
    pte_path: Path | None
    io_qparams_path: Path | None
    io_qparams_payload: dict[str, Any] | None


class RIFEWrapper(torch.nn.Module):
    def __init__(self, flownet: torch.nn.Module) -> None:
        super().__init__()
        self.flownet = flownet

    def forward(self, img0: torch.Tensor, img1: torch.Tensor) -> torch.Tensor:
        imgs = torch.cat((img0, img1), dim=1)
        _, _, merged = self.flownet(imgs, 0.5, [16, 8, 4, 2, 1])
        return merged[-1]


def validate_input_shape(height: int, width: int) -> None:
    if height <= 0 or width <= 0:
        raise ValueError("--height and --width must be positive.")
    if height % RIFE_SHAPE_ALIGNMENT != 0 or width % RIFE_SHAPE_ALIGNMENT != 0:
        raise ValueError(
            "RIFE inputs must be multiples of "
            f"{RIFE_SHAPE_ALIGNMENT}. Got height={height}, width={width}."
        )


def load_rife_model(
    model_root: Path,
    checkpoint: Path | None = None,
    model_class: str = "IFNet",
) -> torch.nn.Module:
    """Load a selected RIFE class with an optional checkpoint.

    Args:
        model_root (Path): Practical-RIFE source directory.
        checkpoint (Path | None): Weights to load, or None to keep the model's
            initial weights.
        model_class (str): Class name in train_log.IFNet_HDv3.

    Returns:
        torch.nn.Module: Evaluation wrapper accepting two input frames.

    """
    if not model_root.exists():
        raise FileNotFoundError(f"Practical-RIFE repo not found: {model_root}")
    sys.path.insert(0, str(model_root))
    ifnet_module = importlib.import_module("train_log.IFNet_HDv3")
    ifnet = cast(Any, ifnet_module)
    if hasattr(ifnet, "backwarp_tenGrid"):
        ifnet.backwarp_tenGrid.clear()
    try:
        model_type = getattr(ifnet, model_class)
    except AttributeError as error:
        raise ValueError(f"Unknown RIFE model class {model_class!r}") from error
    flownet = model_type()
    if checkpoint is not None:
        checkpoint_data = torch.load(
            checkpoint,
            map_location=torch.device("cpu"),
            weights_only=True,
        )
        if not isinstance(checkpoint_data, dict):
            raise TypeError(f"Unexpected RIFE checkpoint type: {type(checkpoint_data)}")
        state_dict = {
            key.removeprefix("module."): value for key, value in checkpoint_data.items()
        }
        incompatible_keys = flownet.load_state_dict(state_dict, strict=False)
        if incompatible_keys.missing_keys:
            raise RuntimeError(
                f"Missing RIFE checkpoint keys: {incompatible_keys.missing_keys}"
            )
    return RIFEWrapper(flownet).eval()


def clone_model(
    model: torch.nn.Module,
    *,
    channels_last: bool = False,
) -> torch.nn.Module:
    cloned_model = copy.deepcopy(model).eval()
    if channels_last:
        cast(Any, cloned_model).to(memory_format=torch.channels_last)
    return cloned_model


def resolve_path(path_text: str, base_dir: Path) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = base_dir / path
    return path


def split_triple_line(line: str) -> list[str]:
    return [part for part in re.split(r"[\s,]+", line.strip()) if part]


def triple_list_has_header(first_line: str) -> bool:
    fields = {part.lower() for part in split_triple_line(first_line)}
    return {"input0", "input1", "target"}.issubset(fields)


def load_triples_list(path: Path) -> list[FrameTriple]:
    triples: list[FrameTriple] = []
    base_dir = path.parent
    with path.open(encoding="utf-8", newline="") as file:
        first_line = file.readline()
        file.seek(0)
        if triple_list_has_header(first_line):
            reader = csv.DictReader(file)
            for index, row in enumerate(reader):
                if row is None:
                    continue
                triples.append(
                    FrameTriple(
                        name=row.get("name") or f"triple_{index:05d}",
                        input0=resolve_path(row["input0"], base_dir),
                        input1=resolve_path(row["input1"], base_dir),
                        target=resolve_path(row["target"], base_dir),
                    )
                )
            return triples

        for line_number, line in enumerate(file, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = split_triple_line(line)
            if len(parts) not in (3, 4):
                raise ValueError(
                    "Triple lines must contain 'input0 input1 target' or "
                    "'name input0 input1 target'. "
                    f"Bad line {line_number}: {line.rstrip()}"
                )
            if len(parts) == 3:
                name = f"triple_{len(triples):05d}"
                input0, input1, target = parts
            else:
                name, input0, input1, target = parts
            triples.append(
                FrameTriple(
                    name=name,
                    input0=resolve_path(input0, base_dir),
                    input1=resolve_path(input1, base_dir),
                    target=resolve_path(target, base_dir),
                )
            )
    return triples


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def discover_triples(root: Path, stride: int) -> list[FrameTriple]:
    if stride <= 0:
        raise ValueError("--sequence-stride must be positive.")

    triples: list[FrameTriple] = []
    directories = [root] + sorted(path for path in root.rglob("*") if path.is_dir())
    for directory in directories:
        images = image_files(directory)
        if len(images) < 3:
            continue
        relative = directory.relative_to(root) if directory != root else Path("root")
        prefix = "__".join(relative.parts)
        for index in range(0, len(images) - 2, stride):
            triples.append(
                FrameTriple(
                    name=f"{prefix}_{index:05d}",
                    input0=images[index],
                    input1=images[index + 2],
                    target=images[index + 1],
                )
            )
    return triples


def make_random_triples(count: int) -> list[FrameTriple]:
    return [
        FrameTriple(
            name=f"random_{index:05d}",
            input0=None,
            input1=None,
            target=None,
            synthetic=True,
        )
        for index in range(count)
    ]


def validate_triples(triples: Iterable[FrameTriple]) -> list[FrameTriple]:
    validated = list(triples)
    if not validated:
        raise ValueError("No frame triples were found.")
    missing = [
        str(path)
        for triple in validated
        for path in (triple.input0, triple.input1, triple.target)
        if path is not None and not path.exists()
    ]
    if missing:
        raise FileNotFoundError("Missing frame files:\n" + "\n".join(missing[:20]))
    return validated


def load_image(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def preprocess_image(
    image: torch.Tensor,
    *,
    height: int,
    width: int,
    mode: str,
) -> torch.Tensor:
    current_height, current_width = image.shape[-2:]
    if current_height == height and current_width == width:
        return image

    if mode == "center-crop":
        if current_height < height or current_width < width:
            raise ValueError(
                "Image is smaller than the requested crop. Use "
                "--preprocess resize or provide larger frames."
            )
        top = (current_height - height) // 2
        left = (current_width - width) // 2
        return image[:, top : top + height, left : left + width].contiguous()

    if mode == "resize":
        resized = F.interpolate(
            image.unsqueeze(0),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        return resized.squeeze(0).contiguous()

    raise ValueError(f"Unsupported preprocess mode: {mode}")


def load_triple_tensors(
    triple: FrameTriple,
    *,
    height: int,
    width: int,
    preprocess: str,
    random_seed: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    if triple.synthetic:
        index_text = triple.name.rsplit("_", maxsplit=1)[-1]
        generator = torch.Generator().manual_seed(random_seed + int(index_text))
        input0 = torch.rand((1, 3, height, width), generator=generator).contiguous(
            memory_format=torch.channels_last
        )
        input1 = torch.rand((1, 3, height, width), generator=generator).contiguous(
            memory_format=torch.channels_last
        )
        target = torch.rand((1, 3, height, width), generator=generator).contiguous(
            memory_format=torch.channels_last
        )
        return (input0, input1), target

    if triple.input0 is None or triple.input1 is None or triple.target is None:
        raise ValueError(f"Frame triple is missing paths: {triple.name}")

    frames = [
        preprocess_image(
            load_image(path),
            height=height,
            width=width,
            mode=preprocess,
        )
        for path in (triple.input0, triple.input1, triple.target)
    ]
    input0, input1, target = [
        frame.unsqueeze(0).contiguous(memory_format=torch.channels_last)
        for frame in frames
    ]
    return (input0, input1), target


def gaussian_window(
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
    height: int,
    width: int,
) -> torch.Tensor:
    window_size = min(11, height, width)
    if window_size % 2 == 0:
        window_size -= 1
    window_size = max(window_size, 1)
    sigma = max(window_size / 6.0, 1e-3)

    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def batch_psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(prediction, target, reduction="none").mean(dim=(1, 2, 3))
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-12))


def batch_ssim(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    channels = prediction.shape[1]
    kernel = gaussian_window(
        channels,
        prediction.device,
        prediction.dtype,
        prediction.shape[-2],
        prediction.shape[-1],
    )
    padding = kernel.shape[-1] // 2
    c1 = 0.01**2
    c2 = 0.03**2

    mu_x = F.conv2d(prediction, kernel, padding=padding, groups=channels)
    mu_y = F.conv2d(target, kernel, padding=padding, groups=channels)
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    sigma_x_sq = (
        F.conv2d(prediction * prediction, kernel, padding=padding, groups=channels)
        - mu_x_sq
    )
    sigma_y_sq = (
        F.conv2d(target * target, kernel, padding=padding, groups=channels) - mu_y_sq
    )
    sigma_xy = (
        F.conv2d(prediction * target, kernel, padding=padding, groups=channels) - mu_xy
    )

    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    )
    return ssim_map.mean(dim=(1, 2, 3))


def tensor_metrics(
    prediction: torch.Tensor, reference: torch.Tensor
) -> dict[str, float]:
    prediction = prediction.detach().cpu().to(torch.float64)
    reference = reference.detach().cpu().to(torch.float64)
    error = prediction - reference
    abs_error = error.abs()
    mse = error.pow(2).mean().item()
    reference_norm = reference.norm().item()
    error_norm = error.norm().item()
    prediction_norm = prediction.norm().item()

    if reference_norm > 0.0 and error_norm > 0.0:
        sqnr = 20.0 * math.log10(reference_norm / error_norm)
    elif error_norm == 0.0:
        sqnr = float("inf")
    else:
        sqnr = float("-inf")

    if reference_norm > 0.0 and prediction_norm > 0.0:
        cosine = torch.dot(reference.flatten(), prediction.flatten()).item() / (
            reference_norm * prediction_norm
        )
    else:
        cosine = float("nan")

    return {
        "mae": float(abs_error.mean().item()),
        "max_abs": float(abs_error.max().item()),
        "mse": float(mse),
        "rmse": float(math.sqrt(mse)),
        "sqnr": float(sqnr),
        "cosine": float(cosine),
    }


def quality_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, float]:
    clamped = prediction.detach().cpu().clamp(0.0, 1.0)
    target = target.detach().cpu()
    metrics = tensor_metrics(prediction, target)
    metrics.update(
        {
            "psnr": float(batch_psnr(clamped, target).mean().item()),
            "ssim": float(batch_ssim(clamped, target).mean().item()),
            "output_min": float(prediction.detach().cpu().min().item()),
            "output_max": float(prediction.detach().cpu().max().item()),
        }
    )
    return metrics


def mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan")
    return float(sum(finite) / len(finite))


def aggregate_metrics(rows: list[dict[str, Any]], prefix: str) -> dict[str, float]:
    aggregate = {}
    for metric in (
        "mae",
        "max_abs",
        "mse",
        "rmse",
        "sqnr",
        "cosine",
        "psnr",
        "ssim",
        "output_min",
        "output_max",
    ):
        values = [
            float(row[f"{prefix}_{metric}"])
            for row in rows
            if f"{prefix}_{metric}" in row and row[f"{prefix}_{metric}"] is not None
        ]
        if values:
            aggregate[f"{prefix}_{metric}_mean"] = mean(values)
            aggregate[f"{prefix}_{metric}_min"] = float(min(values))
            aggregate[f"{prefix}_{metric}_max"] = float(max(values))
    return aggregate


def format_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.6g}"
    return str(value)


def run_model(
    model: torch.nn.Module,
    inputs: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    with torch.no_grad():
        output = model(
            inputs[0].contiguous(memory_format=torch.channels_last),
            inputs[1].contiguous(memory_format=torch.channels_last),
        )
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Expected tensor output, got {type(output)}")
    return output.contiguous(memory_format=torch.channels_last)


def target_name(target: Any) -> str:
    if isinstance(target, str):
        return target
    name = getattr(target, "__name__", None)
    if name:
        return str(name)
    return str(target)


def node_arg_names(node: torch.fx.Node) -> list[str]:
    names: list[str] = []

    def collect(value: Any) -> Any:
        if isinstance(value, torch.fx.Node):
            names.append(value.name)
        return value

    torch.fx.node.map_arg((node.args, node.kwargs), collect)
    return names


def is_quantize_node(name: str) -> bool:
    return name.startswith(("quantize_per_tensor", "quantize_per_channel"))


def is_dequantize_node(name: str) -> bool:
    return name.startswith(("dequantize_per_tensor", "dequantize_per_channel"))


def is_quantized_op_name(name: str) -> bool:
    return (
        "quantized_decomposed" in name
        or name.startswith("quantized.")
        or ".quantized_" in name
    )


def quantization_coverage(graph_module: torch.nn.Module) -> dict[str, Any]:
    graph = getattr(graph_module, "graph", None)
    if graph is None:
        return {
            "status": "unavailable",
            "reason": f"Model has no FX graph: {type(graph_module)}",
        }

    quantized_value_names: set[str] = set()
    rows: list[dict[str, Any]] = []
    status_counter: Counter[str] = Counter()
    op_counter: Counter[tuple[str, str]] = Counter()

    for node in graph.nodes:
        name = target_name(node.target)
        input_names = node_arg_names(node)
        quantized_inputs = [
            input_name
            for input_name in input_names
            if input_name in quantized_value_names
        ]
        status = "not_compute"
        output_quantized = False

        if node.op == "placeholder":
            status = "graph_input_fp32"
        elif node.op == "get_attr":
            status = "parameter_or_buffer"
        elif node.op == "output":
            status = "graph_output"
        elif is_quantize_node(name):
            status = "quantize_boundary"
            output_quantized = True
        elif is_dequantize_node(name):
            status = "dequantize_boundary"
        elif is_quantized_op_name(name):
            status = "quantized_op"
            output_quantized = True
        elif quantized_inputs:
            status = "quantized_context_op"
            output_quantized = True
        elif node.op == "call_function":
            status = "fp32_or_fallback_op"

        if output_quantized:
            quantized_value_names.add(node.name)

        rows.append(
            {
                "index": len(rows),
                "name": node.name,
                "op": node.op,
                "target": name,
                "status": status,
                "input_nodes": input_names,
                "quantized_input_nodes": quantized_inputs,
                "output_quantized": output_quantized,
            }
        )
        status_counter[status] += 1
        op_counter[(name, status)] += 1

    op_rows = [
        {"target": target, "status": status, "count": count}
        for (target, status), count in sorted(
            op_counter.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    return {
        "status": "ok",
        "summary": {
            "node_count": len(rows),
            "status_counts": dict(status_counter),
            "unique_op_status_count": len(op_rows),
        },
        "op_status_counts": op_rows,
        "nodes": rows,
    }


def histogram_qat_config(
    config: QuantizationConfig, *, learn_scales: bool = False
) -> QuantizationConfig:
    """Use cumulative activation ranges for tensors sharing QAT observers.

    Args:
        config (QuantizationConfig): QAT configuration to customize.
        learn_scales (bool): Prepare learnable INT8 activation scales.

    Returns:
        QuantizationConfig: Configuration retaining weight and bias policies.

    """
    spec = cast(QuantizationSpec, config.input_activation)
    fake_quant = LearnableFakeQuantize if learn_scales else FakeQuantize
    activation = replace(
        spec,
        observer_or_fake_quant_ctr=fake_quant.with_args(
            observer=HistogramObserver.with_args(eps=2**-16),
        ),
    )
    return replace(config, input_activation=activation, output_activation=activation)


def make_quantizer(
    *,
    is_qat: bool,
    io_quantization: str,
    accuracy: bool = False,
    flow_mask: bool = False,
) -> VgfQuantizer:
    compile_spec = cast(
        VgfCompileSpec, VgfCompileSpec()._set_preserve_io_quantization(True)
    )
    if accuracy and io_quantization not in ("int8", "uint8"):
        raise ValueError("The accuracy recipe requires INT8 or UINT8 IO.")
    if flow_mask and not accuracy:
        raise ValueError("Flow/mask export requires the accuracy recipe.")
    quantizer = (
        FullRangeImageQuantizer(
            compile_spec, use_composable_quantizer=True, flow_mask=flow_mask
        )
        if accuracy
        else VgfQuantizer(compile_spec, use_composable_quantizer=True)
    )
    global_config: QuantizationConfig = get_vgf_snorm_quantization_config(is_qat=is_qat)
    if is_qat:
        global_config = histogram_qat_config(global_config, learn_scales=accuracy)
    quantizer.set_global(global_config)
    configure_rife_vgf_quantizer(quantizer)

    if io_quantization == "int8":
        quantizer.set_io(global_config)
    elif io_quantization == "uint8":
        io_config: QuantizationConfig = get_uint8_io_quantization_config(is_qat=is_qat)
        if is_qat:
            io_config = histogram_qat_config(io_config)
        quantizer.set_io(io_config)
    elif io_quantization == "none":
        quantizer.set_io(None)
    else:
        raise ValueError(f"Unsupported IO quantization: {io_quantization}")
    return quantizer


def make_vgf_compile_spec(output_dir: Path) -> VgfCompileSpec:
    compile_spec = cast(
        VgfCompileSpec, VgfCompileSpec()._set_preserve_io_quantization(True)
    )
    compile_spec.dump_intermediate_artifacts_to(str(output_dir))
    return compile_spec


def quant_args_to_dict(quant_args: Sequence[Any]) -> dict[str, Any]:
    scale, zero_point, qmin, qmax, dtype = quant_args
    return {
        "scale": float(scale),
        "zero_point": int(zero_point),
        "qmin": int(qmin),
        "qmax": int(qmax),
        "dtype": str(dtype),
    }


def build_ptq_model(
    model: torch.nn.Module,
    calibration_inputs: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    io_quantization: str,
    prune_layers: Sequence[str] = (),
    accuracy: bool = False,
    flow_mask: bool = False,
) -> QuantizedModel:
    model = clone_model(model, channels_last=True)
    pruner = TwoOfFourPruner(model, prune_layers)
    calibration_inputs = [
        (
            inputs[0].contiguous(memory_format=torch.channels_last),
            inputs[1].contiguous(memory_format=torch.channels_last),
        )
        for inputs in calibration_inputs
    ]
    exported_model = export(model, calibration_inputs[0], strict=True).module(
        check_guards=False
    )
    cast(Any, exported_model).to(memory_format=torch.channels_last)
    quantizer = make_quantizer(
        is_qat=False,
        io_quantization=io_quantization,
        accuracy=accuracy,
        flow_mask=flow_mask,
    )
    prepared_model = prepare_pt2e(exported_model, quantizer)
    cast(Any, prepared_model).to(memory_format=torch.channels_last)
    prepared_model = move_exported_model_to_eval(prepared_model)
    pruner.apply_(prepared_model)

    with torch.no_grad():
        for inputs in calibration_inputs:
            prepared_model(*inputs)

    converted_model = convert_pt2e(prepared_model)
    cast(Any, converted_model).to(memory_format=torch.channels_last)
    return QuantizedModel(
        model=(
            RifePrecisionModel(converted_model, flow_mask=flow_mask)
            if accuracy
            else converted_model
        ),
        coverage=quantization_coverage(converted_model),
    )


def qat_optimizers(model, lr):
    """Keep learned scales in Adam and model weights in momentum SGD."""
    scales = []
    for module in model.modules():
        if isinstance(module, LearnableFakeQuantize):
            module.enable_range_learning()
            module.zero_point.requires_grad_(False)
            scales.append(module.scale)
    scale_ids = {id(scale) for scale in scales}
    weights = [
        p for p in model.parameters() if p.requires_grad and id(p) not in scale_ids
    ]
    optimizers = [torch.optim.SGD(weights, lr=lr, momentum=0.9)]
    if scales:
        optimizers.append(
            torch.optim.Adam(
                [
                    {"params": [scale], "lr": float(scale.detach()) * 1e-3}
                    for scale in scales
                ]
            )
        )
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
    return optimizers, scales


def qat_lr_multiplier(update, samples, epochs):
    """Use the measured 32-update warmup and two-stage cosine schedule."""
    step, total = update + 1, samples * epochs
    end = min(2 * samples, total)
    warmup = min(32, end - 1)
    floor = 0.1 if end < total else 0.01
    if step <= end:
        progress = max(0, step - warmup) / max(end - warmup, 1)
        return (floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2) * min(
            1, step / max(warmup, 1)
        )
    return 0.01 + 0.045 * (1 + math.cos(math.pi * (step - end) / (total - end)))


def build_qat_model(
    model: torch.nn.Module,
    training_samples: list[tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]],
    *,
    steps: int,
    lr: float,
    io_quantization: str,
    prune_layers: Sequence[str] = (),
    accuracy: bool = False,
    flow_mask: bool = False,
    seed: int = 2029,
    calibration_samples: int | None = None,
) -> QuantizedModel:
    model = clone_model(model, channels_last=True)
    pruner = TwoOfFourPruner(model, prune_layers)
    training_samples = [
        (
            (
                inputs[0].contiguous(memory_format=torch.channels_last),
                inputs[1].contiguous(memory_format=torch.channels_last),
            ),
            target.contiguous(memory_format=torch.channels_last),
        )
        for inputs, target in training_samples
    ]
    exported_model = export(model, training_samples[0][0], strict=True).module(
        check_guards=False
    )
    cast(Any, exported_model).to(memory_format=torch.channels_last)
    quantizer = make_quantizer(
        is_qat=True,
        io_quantization=io_quantization,
        accuracy=accuracy,
        flow_mask=flow_mask,
    )
    prepared_model = prepare_qat_pt2e(exported_model, quantizer)
    cast(Any, prepared_model).to(memory_format=torch.channels_last)
    prepared_model = move_exported_model_to_train(prepared_model)
    pruner.apply_(prepared_model)
    # Shared observers must collect a common range before weight updates.
    prepared_model.apply(disable_fake_quant)
    with torch.no_grad():
        for inputs, _ in training_samples[:calibration_samples]:
            prepared_model(*inputs)
    prepared_model.apply(disable_observer)
    prepared_model.apply(enable_fake_quant)
    training_model = (
        floating_tail(prepared_model, prepared=True, flow_mask=flow_mask)
        if accuracy
        else prepared_model
    )
    optimizers, scales = qat_optimizers(prepared_model, lr)
    for step in range(steps):
        order: Sequence[int] = range(len(training_samples))
        if accuracy:
            generator = torch.Generator().manual_seed(seed + step + 1)
            order = torch.randperm(len(training_samples), generator=generator).tolist()
        total_loss = 0.0
        for offset, index in enumerate(order):
            inputs, target = training_samples[index]
            multiplier = (
                qat_lr_multiplier(step * len(order) + offset, len(order), steps)
                if accuracy
                else 1.0
            )
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = group["initial_lr"] * multiplier
                optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(training_model(*inputs), target)
            objective = torch.log(loss + 1e-8) if accuracy else loss
            if not torch.isfinite(objective):
                raise RuntimeError("Non-finite QAT loss.")
            objective.backward()
            for optimizer in optimizers:
                optimizer.step()
            with torch.no_grad():
                for scale in scales:
                    if not torch.isfinite(scale).all():
                        raise RuntimeError("Non-finite learned activation scale.")
                    scale.clamp_(min=torch.finfo(scale.dtype).eps)
            pruner.apply_(prepared_model)
            total_loss += float(loss.detach())
        print(f"qat_step={step + 1}/{steps} loss={total_loss / len(order):.6f}")

    prepared_model = move_exported_model_to_eval(prepared_model)
    converted_model = convert_pt2e(prepared_model)
    cast(Any, converted_model).to(memory_format=torch.channels_last)
    return QuantizedModel(
        model=(
            RifePrecisionModel(converted_model, flow_mask=flow_mask)
            if accuracy
            else converted_model
        ),
        coverage=quantization_coverage(converted_model),
    )


def export_vgf_artifact(
    model: torch.nn.Module,
    inputs: tuple[torch.Tensor, torch.Tensor],
    *,
    output_dir: Path,
    name: str,
    io_quantization: str,
    save_pte: bool,
) -> ExportedArtifact:
    artifact_dir = output_dir / f"vgf_{name}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    compile_spec = make_vgf_compile_spec(artifact_dir)
    partitioner = VgfPartitioner(compile_spec)
    precision = model.policy if isinstance(model, RifePrecisionModel) else None
    flow_mask = isinstance(model, RifePrecisionModel) and model.flow_mask
    final_pass = configure_rife_vgf(
        partitioner, precision=None if flow_mask else precision
    )
    if isinstance(model, RifePrecisionModel):
        model = model.export_model
    cast(Any, model).to(memory_format=torch.channels_last)
    inputs = (
        inputs[0].contiguous(memory_format=torch.channels_last),
        inputs[1].contiguous(memory_format=torch.channels_last),
    )
    pte_path = artifact_dir / f"rife_{name}_vgf.pte" if save_pte else None
    io_qparams_path = (
        artifact_dir / f"rife_{name}_vgf_io_qparams.json"
        if io_quantization != "none"
        else None
    )

    print(f"[vgf] exporting {name} model to {artifact_dir} ...")
    try:
        aten_dialect = export(model, args=inputs, strict=True)
        edge_program_manager = to_edge_transform_and_lower(
            aten_dialect,
            partitioner=[partitioner],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        if precision is not None and not flow_mask and not final_pass.applied:
            raise RuntimeError("Requested RIFE precision was not fused.")
    finally:
        configure_rife_vgf()
    io_qparams_payload: dict[str, Any] | None = None
    if io_quantization != "none":
        edge_program = edge_program_manager.exported_program()
        input_qparams = [
            quantize_input(edge_program, input_index)
            for input_index in range(len(inputs))
        ]
        output_qparams = [
            quantize_output(edge_program, i) for i in range(2 if flow_mask else 1)
        ]
        edge_program.graph_module.graph.eliminate_dead_code()
        edge_program.graph_module.recompile()
        io_qparams_payload = {
            "output_kind": "flow-mask" if flow_mask else "image",
            "input_qparams": [
                quant_args_to_dict(quant_args) for quant_args in input_qparams
            ],
            "output_qparams": [
                quant_args_to_dict(quant_args) for quant_args in output_qparams
            ],
        }
        if io_qparams_path is None:
            raise RuntimeError("Expected an IO qparams output path")
        write_json(io_qparams_path, io_qparams_payload)
    if save_pte:
        if pte_path is None:
            raise RuntimeError("Expected a PTE output path")
        save_pte_program(edge_program_manager.to_executorch(), str(pte_path))
        print(f"[vgf] wrote {pte_path}")
    if io_qparams_payload is not None:
        if io_qparams_path is None:
            raise RuntimeError("Expected an IO qparams output path")
        print(f"[vgf] wrote {io_qparams_path}")
    return ExportedArtifact(
        name=name,
        artifact_dir=artifact_dir,
        pte_path=pte_path,
        io_qparams_path=io_qparams_path,
        io_qparams_payload=io_qparams_payload,
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_report(
    path: Path,
    *,
    aggregate: dict[str, Any],
    quantization_reports: dict[str, dict[str, Any]],
) -> None:
    lines = [
        "# RIFE PTQ/QAT Accuracy Report",
        "",
        "## Run",
        "",
        f"- Triples: {aggregate['triple_count']}",
        f"- Input shape: `1x3x{aggregate['height']}x{aggregate['width']}`",
        f"- Mode: `{aggregate['mode']}`",
        f"- 2:4 pruning patterns: `{aggregate['prune_2_4']}`",
        f"- IO quantization: `{aggregate['io_quantization']}`",
        f"- Accuracy recipe: `{aggregate['accuracy_recipe']}`",
        f"- Data source: `{aggregate['data_source']}`",
        f"- Random seed: `{aggregate['random_seed']}`",
        "",
        "## Aggregate",
        "",
        "| Metric | Mean | Min | Max |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("eager_psnr", "Eager PSNR"),
        ("eager_ssim", "Eager SSIM"),
        ("eager_channels_last_psnr", "Eager Channels-Last PSNR"),
        ("eager_channels_last_ssim", "Eager Channels-Last SSIM"),
        ("eager_channels_last_vs_eager_mae", "Eager Channels-Last vs eager MAE"),
        ("eager_channels_last_vs_eager_sqnr", "Eager Channels-Last vs eager SQNR"),
        ("eager_pruned_psnr", "Pruned eager FP32 PSNR"),
        ("eager_pruned_ssim", "Pruned eager FP32 SSIM"),
        ("eager_pruned_vs_eager_mae", "Pruned eager vs dense eager MAE"),
        ("eager_pruned_vs_eager_sqnr", "Pruned eager vs dense eager SQNR"),
        ("ptq_psnr", "PTQ PSNR"),
        ("ptq_ssim", "PTQ SSIM"),
        ("ptq_vs_eager_mae", "PTQ vs eager MAE"),
        ("ptq_vs_eager_sqnr", "PTQ vs eager SQNR"),
        ("ptq_vs_eager_pruned_mae", "PTQ vs pruned eager MAE"),
        ("ptq_vs_eager_pruned_sqnr", "PTQ vs pruned eager SQNR"),
        ("qat_psnr", "QAT PSNR"),
        ("qat_ssim", "QAT SSIM"),
        ("qat_vs_eager_mae", "QAT vs eager MAE"),
        ("qat_vs_eager_sqnr", "QAT vs eager SQNR"),
        ("qat_vs_eager_pruned_mae", "QAT vs pruned eager MAE"),
        ("qat_vs_eager_pruned_sqnr", "QAT vs pruned eager SQNR"),
    ):
        if f"{key}_mean" not in aggregate:
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    format_metric(aggregate.get(f"{key}_mean")),
                    format_metric(aggregate.get(f"{key}_min")),
                    format_metric(aggregate.get(f"{key}_max")),
                ]
            )
            + " |"
        )

    if quantization_reports:
        lines.extend(
            [
                "",
                "## Quantization Coverage",
                "",
                "| Mode | Nodes | Quantized Ops | Quantized Context Ops | "
                "FP32/Fallback Ops | Quantize Boundaries | "
                "Dequantize Boundaries |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, report in sorted(quantization_reports.items()):
            summary = report.get("summary", {})
            counts = summary.get("status_counts", {})
            lines.append(
                "| "
                + " | ".join(
                    [
                        name,
                        format_metric(summary.get("node_count")),
                        format_metric(counts.get("quantized_op", 0)),
                        format_metric(counts.get("quantized_context_op", 0)),
                        format_metric(counts.get("fp32_or_fallback_op", 0)),
                        format_metric(counts.get("quantize_boundary", 0)),
                        format_metric(counts.get("dequantize_boundary", 0)),
                    ]
                )
                + " |"
            )

    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `metrics.json`: full aggregate and per-triple metrics.",
            "- `metrics.csv`: tabular per-triple metrics.",
            "- `quantization_coverage/`: PTQ/QAT graph coverage reports.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_quantization_coverage(
    output_dir: Path,
    name: str,
    coverage: dict[str, Any],
) -> None:
    coverage_dir = output_dir / "quantization_coverage"
    coverage_dir.mkdir(parents=True, exist_ok=True)
    write_json(coverage_dir / f"{name}.json", coverage)
    if coverage.get("status") != "ok":
        return
    write_csv(coverage_dir / f"{name}_nodes.csv", coverage["nodes"])
    write_csv(
        coverage_dir / f"{name}_op_status_counts.csv", coverage["op_status_counts"]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="WARNING",
        help="Python logging level. Use DEBUG to inspect VGF shader fusion.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--triples-root",
        type=Path,
        help=(
            "Directory containing frame sequences. Each directory with at "
            "least three images is interpreted as frame0, frame2, target "
            "frame1 triples."
        ),
    )
    source.add_argument(
        "--triples-list",
        type=Path,
        help=(
            "CSV or text file containing triples. Header form: "
            "name,input0,input1,target. Text form: input0 input1 target."
        ),
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        required=True,
        help="Path to a Practical-RIFE repo containing train_log/IFNet_HDv3.py.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Path to a Practical-RIFE checkpoint. Omit to use the model's "
            "initial weights."
        ),
    )
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument(
        "--preprocess",
        choices=("resize", "center-crop"),
        default="resize",
        help="How to produce the fixed model input shape.",
    )
    parser.add_argument(
        "--sequence-stride",
        type=int,
        default=2,
        help="Stride between discovered sliding-window triples.",
    )
    parser.add_argument(
        "--max-triples",
        type=int,
        default=30,
        help="Maximum number of triples to evaluate.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2026,
        help="Seed used when explicit random smoke-test samples are created.",
    )
    parser.add_argument(
        "--allow-random-data",
        action="store_true",
        help=(
            "Allow deterministic random data when --triples-list is missing. "
            "Only use this for smoke testing, not accuracy measurement."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("eager", "ptq", "both", "qat", "all"),
        default="both",
        help=(
            "eager=FP32 only, ptq=PTQ only, both=eager+PTQ, "
            "qat=eager+QAT, all=eager+PTQ+QAT."
        ),
    )
    parser.add_argument(
        "--model-class",
        default="IFNet",
        help="Class in practical-rife train_log.IFNet_HDv3 (for example IFNetTwoBlock).",
    )
    parser.add_argument(
        "--prune-2-4",
        action="append",
        default=[],
        metavar="LAYER_PATTERN",
        help=(
            "Prune matching Conv2d layers for eager evaluation, PTQ or QAT "
            "with fixed 2:4 input-channel masks. Repeat for multiple patterns."
        ),
    )
    parser.add_argument(
        "--io-quantization",
        choices=("uint8", "int8", "none"),
        default="uint8",
        help=(
            "Model IO quantization for PTQ/QAT. uint8 preserves external "
            "image IO; int8 uses symmetric IO; none leaves model IO FP32."
        ),
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=8,
        help="Number of triples used to calibrate PTQ.",
    )
    parser.add_argument(
        "--qat-samples",
        type=int,
        default=8,
        help="Number of triples used for QAT training.",
    )
    parser.add_argument(
        "--qat-steps",
        type=int,
        default=3,
        help="Number of QAT epochs over the selected samples.",
    )
    parser.add_argument(
        "--qat-lr",
        type=float,
        default=1.0e-5,
        help="Learning rate for the QAT optimizer.",
    )
    parser.add_argument(
        "--accuracy-recipe",
        action="store_true",
        help="Use full-range INT8 images, learned activation scales, log-MSE QAT and floating shader intermediates.",
    )
    parser.add_argument(
        "--output-kind",
        choices=("image", "flow-mask"),
        default="image",
        help="Export INT8 flow and mask instead of RGB; accuracy still scores reconstructed images.",
    )
    parser.add_argument(
        "--export-vgf",
        choices=("none", "ptq", "qat", "all"),
        default="none",
        help=(
            "Optionally lower the selected quantized model to VGF after "
            "accuracy evaluation. This writes artifacts under --output-dir."
        ),
    )
    parser.add_argument(
        "--save-pte",
        action="store_true",
        help="Also save an ExecuTorch .pte after VGF lowering.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EXECUTORCH_ROOT / "out" / "rife_qat_example_768x384",
        help="Directory for metrics and coverage reports.",
    )
    return parser.parse_args()


def load_requested_triples(args: argparse.Namespace) -> list[FrameTriple]:
    if args.triples_list is not None:
        if args.triples_list.exists():
            triples = load_triples_list(args.triples_list)
        elif args.allow_random_data:
            print(
                "WARNING: --triples-list was not found: "
                f"{args.triples_list}. Creating and using random data. "
                "Random data is only suitable for flow smoke testing, not "
                "real accuracy assessment."
            )
            triples = make_random_triples(args.max_triples)
        else:
            raise FileNotFoundError(
                f"--triples-list was not found: {args.triples_list}. "
                "Pass an existing triples file for accuracy measurement, "
                "or add --allow-random-data for smoke testing."
            )
    else:
        triples = discover_triples(args.triples_root, args.sequence_stride)
    return validate_triples(triples)[: args.max_triples]


def data_source(triples: list[FrameTriple]) -> str:
    return "random" if all(triple.synthetic for triple in triples) else "frames"


def validate_args(args: argparse.Namespace) -> None:
    validate_input_shape(args.height, args.width)
    if args.output_kind == "flow-mask" and not args.accuracy_recipe:
        raise ValueError("--output-kind flow-mask requires --accuracy-recipe.")
    if args.output_kind == "flow-mask" and args.io_quantization == "none":
        raise ValueError("--output-kind flow-mask requires int8 or uint8 IO.")
    if args.max_triples <= 0:
        raise ValueError("--max-triples must be positive.")
    if args.calibration_samples <= 0:
        raise ValueError("--calibration-samples must be positive.")
    if args.qat_samples <= 0:
        raise ValueError("--qat-samples must be positive.")
    if args.qat_steps <= 0:
        raise ValueError("--qat-steps must be positive.")
    if args.qat_lr <= 0.0:
        raise ValueError("--qat-lr must be positive.")
    if args.export_vgf in ("ptq", "all") and args.mode not in (
        "ptq",
        "both",
        "all",
    ):
        raise ValueError("--export-vgf ptq requires --mode ptq, both, or all.")
    if args.export_vgf in ("qat", "all") and args.mode not in ("qat", "all"):
        raise ValueError("--export-vgf qat requires --mode qat or all.")


def build_requested_quantized_models(
    args: argparse.Namespace,
    model: torch.nn.Module,
    triples: list[FrameTriple],
) -> tuple[torch.nn.Module | None, torch.nn.Module | None, dict[str, dict[str, Any]]]:
    run_ptq = args.mode in ("ptq", "both", "all")
    run_qat = args.mode in ("qat", "all")
    ptq_model = None
    quantization_reports: dict[str, dict[str, Any]] = {}

    if run_ptq:
        calibration_inputs = [
            load_triple_tensors(
                triple,
                height=args.height,
                width=args.width,
                preprocess=args.preprocess,
                random_seed=args.random_seed,
            )[0]
            for triple in triples[: args.calibration_samples]
        ]
        print(f"Building PTQ model with {len(calibration_inputs)} samples.")
        ptq = build_ptq_model(
            model,
            calibration_inputs,
            io_quantization=args.io_quantization,
            prune_layers=args.prune_2_4,
            accuracy=args.accuracy_recipe,
            flow_mask=args.output_kind == "flow-mask",
        )
        ptq_model = ptq.model
        quantization_reports["ptq"] = ptq.coverage

    qat_model = None
    if run_qat:
        training_samples = [
            load_triple_tensors(
                triple,
                height=args.height,
                width=args.width,
                preprocess=args.preprocess,
                random_seed=args.random_seed,
            )
            for triple in triples[: args.qat_samples]
        ]
        print(
            "Building QAT model with "
            f"{len(training_samples)} samples and {args.qat_steps} steps."
        )
        qat = build_qat_model(
            model,
            training_samples,
            steps=args.qat_steps,
            lr=args.qat_lr,
            io_quantization=args.io_quantization,
            prune_layers=args.prune_2_4,
            accuracy=args.accuracy_recipe,
            flow_mask=args.output_kind == "flow-mask",
            seed=args.random_seed,
            calibration_samples=(
                args.calibration_samples if args.accuracy_recipe else None
            ),
        )
        qat_model = qat.model
        quantization_reports["qat"] = qat.coverage

    return ptq_model, qat_model, quantization_reports


def export_requested_vgf_artifacts(
    args: argparse.Namespace,
    triples: list[FrameTriple],
    ptq_model: torch.nn.Module | None,
    qat_model: torch.nn.Module | None,
) -> dict[str, ExportedArtifact]:
    artifacts: dict[str, ExportedArtifact] = {}
    if args.export_vgf == "none":
        return artifacts

    inputs, _target = load_triple_tensors(
        triples[0],
        height=args.height,
        width=args.width,
        preprocess=args.preprocess,
        random_seed=args.random_seed,
    )
    if args.export_vgf in ("ptq", "all"):
        if ptq_model is None:
            raise RuntimeError("PTQ VGF export requested, but PTQ was not built.")
        artifacts["ptq"] = export_vgf_artifact(
            ptq_model,
            inputs,
            output_dir=args.output_dir,
            name="ptq",
            io_quantization=args.io_quantization,
            save_pte=args.save_pte,
        )
    if args.export_vgf in ("qat", "all"):
        if qat_model is None:
            raise RuntimeError("QAT VGF export requested, but QAT was not built.")
        artifacts["qat"] = export_vgf_artifact(
            qat_model,
            inputs,
            output_dir=args.output_dir,
            name="qat",
            io_quantization=args.io_quantization,
            save_pte=args.save_pte,
        )
    return artifacts


def update_row_with_prediction_metrics(
    row: dict[str, Any],
    *,
    prefix: str,
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> None:
    for key, value in quality_metrics(prediction, target).items():
        row[f"{prefix}_{key}"] = value


def update_row_with_delta_metrics(
    row: dict[str, Any],
    *,
    prefix: str,
    prediction: torch.Tensor,
    reference: torch.Tensor,
) -> None:
    for key, value in tensor_metrics(prediction, reference).items():
        row[f"{prefix}_{key}"] = value


def qparam_dtype(dtype_text: str) -> torch.dtype:
    if dtype_text == "torch.int8":
        return torch.int8
    if dtype_text == "torch.uint8":
        return torch.uint8
    raise ValueError(f"Unsupported runtime qparam dtype: {dtype_text}")


def quantize_tensor_for_runtime(
    tensor: torch.Tensor,
    quant_args: dict[str, Any],
) -> torch.Tensor:
    scale = float(quant_args["scale"])
    zero_point = int(quant_args["zero_point"])
    qmin = int(quant_args["qmin"])
    qmax = int(quant_args["qmax"])
    dtype = qparam_dtype(str(quant_args["dtype"]))
    quantized = torch.round(tensor / scale + zero_point)
    quantized = quantized.clamp(qmin, qmax).to(dtype)
    return quantized.contiguous(memory_format=torch.channels_last)


def dequantize_tensor_from_runtime(
    tensor: torch.Tensor,
    quant_args: dict[str, Any],
) -> torch.Tensor:
    scale = float(quant_args["scale"])
    zero_point = int(quant_args["zero_point"])
    dequantized = (tensor.to(torch.float32) - zero_point) * scale
    return dequantized.contiguous(memory_format=torch.channels_last)


def try_get_runtime() -> tuple[Any | None, list[str]]:
    warnings: list[str] = []
    try:
        from executorch.runtime import Runtime
    except Exception as error:
        warnings.append(
            "ExecuTorch runtime Python bindings are unavailable; "
            f"skipping runtime numerics ({type(error).__name__}: {error})."
        )
        return None, warnings

    try:
        runtime = Runtime.get()
    except Exception as error:
        warnings.append(
            "ExecuTorch runtime initialization failed; "
            f"skipping runtime numerics ({type(error).__name__}: {error})."
        )
        return None, warnings

    if not runtime.backend_registry.is_available("VgfBackend"):
        warnings.append(
            "VgfBackend is not available in this ExecuTorch runtime build; "
            "skipping runtime numerics."
        )
        return None, warnings
    return runtime, warnings


def execute_runtime_artifact(
    method: Any,
    input_qparams: list[dict[str, Any]] | None,
    output_qparams: list[dict[str, Any]] | None,
    inputs: tuple[torch.Tensor, torch.Tensor],
    reference_model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    runtime_inputs: tuple[torch.Tensor, torch.Tensor]
    if input_qparams is None:
        runtime_inputs = inputs
    else:
        runtime_inputs = (
            quantize_tensor_for_runtime(inputs[0], input_qparams[0]),
            quantize_tensor_for_runtime(inputs[1], input_qparams[1]),
        )
    outputs = method.execute(runtime_inputs)
    if not outputs:
        raise RuntimeError("Runtime returned no outputs")
    if isinstance(reference_model, RifePrecisionModel) and reference_model.flow_mask:
        if len(outputs) != 2 or output_qparams is None or len(output_qparams) != 2:
            raise RuntimeError("Expected quantized flow and mask runtime outputs.")
        flow, mask = [
            dequantize_tensor_from_runtime(torch.as_tensor(value), qparams)
            for value, qparams in zip(outputs, output_qparams)
        ]
        return reference_model.reconstruction(*inputs, flow, mask), runtime_inputs
    output = outputs[0]
    if not isinstance(output, torch.Tensor):
        output = torch.as_tensor(output)
    if output_qparams is not None:
        output = dequantize_tensor_from_runtime(output, output_qparams[0])
    return output, runtime_inputs


def dump_runtime_comparison_outputs(
    output_dir: Path,
    mode_name: str,
    row_name: str,
    reference_output: torch.Tensor,
    runtime_output: torch.Tensor,
    runtime_inputs: tuple[torch.Tensor, torch.Tensor],
) -> None:
    safe_row_name = row_name.replace("..", "__").replace("/", "_").replace("\\", "_")
    dump_dir = output_dir / "runtime_debug" / mode_name / safe_row_name
    dump_dir.mkdir(parents=True, exist_ok=True)
    reference_cpu = reference_output.detach().cpu()
    runtime_cpu = runtime_output.detach().cpu()
    diff_cpu = runtime_cpu - reference_cpu
    np.save(dump_dir / f"{mode_name}.npy", reference_cpu.numpy())
    np.save(dump_dir / f"{mode_name}_runtime.npy", runtime_cpu.numpy())
    np.save(dump_dir / f"{mode_name}_runtime_minus_{mode_name}.npy", diff_cpu.numpy())
    for input_index, runtime_input in enumerate(runtime_inputs):
        # We will feed the input npy array to the application running on device
        # and the runtime expects the data to be stored in NHWC format.
        input_nhwc = runtime_input.permute(0, 2, 3, 1).contiguous()
        np.save(
            dump_dir / f"input_{input_index}.npy",
            input_nhwc.numpy(),
        )


def load_runtime_method_for_artifact(
    runtime: Any,
    mode_name: str,
    artifact: ExportedArtifact,
) -> tuple[Any, list[dict[str, Any]] | None, list[dict[str, Any]] | None] | str:
    if artifact.pte_path is None:
        return f"No .pte was written for {mode_name}; skipping runtime numerics."
    try:
        program = runtime.load_program(str(artifact.pte_path))
        method = program.load_method("forward")
        if method is None:
            raise RuntimeError(f"No forward method found in {artifact.pte_path}")
    except Exception as error:
        return (
            f"{mode_name} runtime initialization failed; skipping runtime numerics "
            f"({type(error).__name__}: {error})."
        )
    return (
        method,
        (
            None
            if artifact.io_qparams_payload is None
            else artifact.io_qparams_payload["input_qparams"]
        ),
        (
            None
            if artifact.io_qparams_payload is None
            else artifact.io_qparams_payload["output_qparams"]
        ),
    )


def evaluate_runtime_artifact_rows(
    args: argparse.Namespace,
    triples: list[FrameTriple],
    rows: list[dict[str, Any]],
    mode_name: str,
    prefix: str,
    method: Any,
    input_qparams: list[dict[str, Any]] | None,
    output_qparams: list[dict[str, Any]] | None,
    reference_model: torch.nn.Module | None,
) -> str | None:
    for index, triple in enumerate(triples):
        inputs, target = load_triple_tensors(
            triple,
            height=args.height,
            width=args.width,
            preprocess=args.preprocess,
            random_seed=args.random_seed,
        )
        try:
            runtime_output, quantized_runtime_inputs = execute_runtime_artifact(
                method,
                input_qparams,
                output_qparams,
                inputs,
                reference_model,
            )
        except Exception as error:
            for processed_row in rows[:index]:
                for key in list(processed_row):
                    if key.startswith(f"{prefix}_"):
                        del processed_row[key]
            mode_name = prefix.removesuffix("_runtime")
            return (
                f"{mode_name} runtime execution failed; skipping remaining runtime numerics "
                f"({type(error).__name__}: {error})."
            )
        update_row_with_prediction_metrics(
            rows[index],
            prefix=prefix,
            prediction=runtime_output,
            target=target,
        )
        if reference_model is not None:
            reference_output = run_model(reference_model, inputs)
            update_row_with_delta_metrics(
                rows[index],
                prefix=f"{prefix}_vs_{mode_name}",
                prediction=runtime_output,
                reference=reference_output,
            )
            dump_runtime_comparison_outputs(
                args.output_dir,
                mode_name,
                rows[index]["name"],
                reference_output,
                runtime_output,
                quantized_runtime_inputs,
            )
    return None


def evaluate_runtime_artifacts(
    args: argparse.Namespace,
    triples: list[FrameTriple],
    artifacts: dict[str, ExportedArtifact],
    rows: list[dict[str, Any]],
    reference_models: dict[str, torch.nn.Module],
) -> list[str]:
    if not artifacts:
        return []
    runtime, warnings = try_get_runtime()
    if runtime is None:
        for warning in warnings:
            print(f"[runtime] warning: {warning}")
        return warnings

    for mode_name, artifact in sorted(artifacts.items()):
        prefix = f"{mode_name}_runtime"
        runtime_artifact = load_runtime_method_for_artifact(
            runtime, mode_name, artifact
        )
        if isinstance(runtime_artifact, str):
            warnings.append(runtime_artifact)
            continue
        method, input_qparams, output_qparams = runtime_artifact
        execution_warning = evaluate_runtime_artifact_rows(
            args,
            triples,
            rows,
            mode_name,
            prefix,
            method,
            input_qparams,
            output_qparams,
            reference_models.get(mode_name),
        )
        if execution_warning is None:
            continue
        warnings.append(execution_warning)
        continue

    for warning in warnings:
        print(f"[runtime] warning: {warning}")
    return warnings


def print_progress(index: int, total: int, row: dict[str, Any]) -> None:
    progress = f"{index + 1}/{total} {row['name']}"
    if "eager_psnr" in row:
        progress += f" eager_psnr={row['eager_psnr']:.3f}"
    if "eager_channels_last_psnr" in row:
        progress += f" eager_cl_psnr={row['eager_channels_last_psnr']:.3f}"
    if "eager_pruned_psnr" in row:
        progress += f" eager_pruned_psnr={row['eager_pruned_psnr']:.3f}"
    if "ptq_psnr" in row:
        progress += f" ptq_psnr={row['ptq_psnr']:.3f}"
    if "qat_psnr" in row:
        progress += f" qat_psnr={row['qat_psnr']:.3f}"
    if "ptq_runtime_psnr" in row:
        progress += f" ptq_runtime_psnr={row['ptq_runtime_psnr']:.3f}"
    if "qat_runtime_psnr" in row:
        progress += f" qat_runtime_psnr={row['qat_runtime_psnr']:.3f}"
    print(progress)


def evaluate_triples(
    args: argparse.Namespace,
    triples: list[FrameTriple],
    eager_model: torch.nn.Module,
    eager_channels_last_model: torch.nn.Module | None,
    ptq_model: torch.nn.Module | None,
    qat_model: torch.nn.Module | None,
    *,
    eager_pruned_model: torch.nn.Module | None = None,
) -> list[dict[str, Any]]:
    run_eager = (
        args.mode in ("eager", "both", "qat", "all") or eager_pruned_model is not None
    )
    rows: list[dict[str, Any]] = []
    for index, triple in enumerate(triples):
        inputs, target = load_triple_tensors(
            triple,
            height=args.height,
            width=args.width,
            preprocess=args.preprocess,
            random_seed=args.random_seed,
        )
        row: dict[str, Any] = {
            "index": index,
            "name": triple.name,
            "input0": str(triple.input0) if triple.input0 is not None else "<random>",
            "input1": str(triple.input1) if triple.input1 is not None else "<random>",
            "target": str(triple.target) if triple.target is not None else "<random>",
            "synthetic": triple.synthetic,
        }
        eager_output = None
        if run_eager:
            eager_output = run_model(eager_model, inputs)
            update_row_with_prediction_metrics(
                row,
                prefix="eager",
                prediction=eager_output,
                target=target,
            )
            if eager_channels_last_model is not None:
                eager_channels_last_output = run_model(
                    eager_channels_last_model, inputs
                )
                update_row_with_prediction_metrics(
                    row,
                    prefix="eager_channels_last",
                    prediction=eager_channels_last_output,
                    target=target,
                )
                update_row_with_delta_metrics(
                    row,
                    prefix="eager_channels_last_vs_eager",
                    prediction=eager_channels_last_output,
                    reference=eager_output,
                )

        eager_pruned_output = None
        if eager_pruned_model is not None:
            assert eager_output is not None
            eager_pruned_output = run_model(eager_pruned_model, inputs)
            update_row_with_prediction_metrics(
                row,
                prefix="eager_pruned",
                prediction=eager_pruned_output,
                target=target,
            )
            update_row_with_delta_metrics(
                row,
                prefix="eager_pruned_vs_eager",
                prediction=eager_pruned_output,
                reference=eager_output,
            )

        if ptq_model is not None:
            ptq_output = run_model(ptq_model, inputs)
            update_row_with_prediction_metrics(
                row,
                prefix="ptq",
                prediction=ptq_output,
                target=target,
            )
            if eager_output is None:
                eager_output = run_model(eager_model, inputs)
            update_row_with_delta_metrics(
                row,
                prefix="ptq_vs_eager",
                prediction=ptq_output,
                reference=eager_output,
            )
            if eager_pruned_output is not None:
                update_row_with_delta_metrics(
                    row,
                    prefix="ptq_vs_eager_pruned",
                    prediction=ptq_output,
                    reference=eager_pruned_output,
                )

        if qat_model is not None:
            qat_output = run_model(qat_model, inputs)
            update_row_with_prediction_metrics(
                row,
                prefix="qat",
                prediction=qat_output,
                target=target,
            )
            if eager_output is None:
                eager_output = run_model(eager_model, inputs)
            update_row_with_delta_metrics(
                row,
                prefix="qat_vs_eager",
                prediction=qat_output,
                reference=eager_output,
            )
            if eager_pruned_output is not None:
                update_row_with_delta_metrics(
                    row,
                    prefix="qat_vs_eager_pruned",
                    prediction=qat_output,
                    reference=eager_pruned_output,
                )

        rows.append(row)
        print_progress(index, len(triples), row)

    return rows


def build_aggregate(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    runtime_warnings: list[str],
) -> dict[str, Any]:
    aggregate: dict[str, Any] = {
        "triple_count": len(rows),
        "height": args.height,
        "width": args.width,
        "preprocess": args.preprocess,
        "mode": args.mode,
        "prune_2_4": args.prune_2_4,
        "io_quantization": args.io_quantization,
        "accuracy_recipe": args.accuracy_recipe,
        "output_kind": args.output_kind,
        "data_source": "random" if rows and rows[0].get("synthetic") else "frames",
        "random_seed": args.random_seed,
        "runtime_warnings": runtime_warnings,
    }
    for prefix in (
        "eager",
        "eager_channels_last",
        "eager_channels_last_vs_eager",
        "eager_pruned",
        "eager_pruned_vs_eager",
        "ptq",
        "ptq_vs_eager",
        "ptq_vs_eager_pruned",
        "qat",
        "qat_vs_eager",
        "qat_vs_eager_pruned",
        "ptq_runtime",
        "ptq_runtime_vs_ptq",
        "qat_runtime",
        "qat_runtime_vs_qat",
    ):
        aggregate.update(aggregate_metrics(rows, prefix))
    return aggregate


def write_outputs(
    args: argparse.Namespace,
    aggregate: dict[str, Any],
    rows: list[dict[str, Any]],
    quantization_reports: dict[str, dict[str, Any]],
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / "metrics.json",
        {
            "aggregate": aggregate,
            "rows": rows,
            "quantization_coverage": {
                name: report.get("summary", report)
                for name, report in quantization_reports.items()
            },
        },
    )
    write_csv(args.output_dir / "metrics.csv", rows)
    for name, report in quantization_reports.items():
        write_quantization_coverage(args.output_dir, name, report)
    write_markdown_report(
        args.output_dir / "report.md",
        aggregate=aggregate,
        quantization_reports=quantization_reports,
    )

    print(f"Wrote {args.output_dir / 'metrics.json'}")
    print(f"Wrote {args.output_dir / 'metrics.csv'}")
    print(f"Wrote {args.output_dir / 'report.md'}")


def print_summary(aggregate: dict[str, Any]) -> None:
    print("")
    print("== Summary ==")
    for prefix, label in (
        ("eager", "eager"),
        ("eager_channels_last", "eager_channels_last"),
        ("eager_pruned", "eager_pruned"),
        ("ptq", "ptq"),
        ("ptq_runtime", "ptq_runtime"),
        ("qat", "qat"),
        ("qat_runtime", "qat_runtime"),
    ):
        if f"{prefix}_psnr_mean" not in aggregate:
            continue
        summary = (
            f"{label}: "
            f"psnr={format_metric(aggregate.get(f'{prefix}_psnr_mean'))} "
            f"ssim={format_metric(aggregate.get(f'{prefix}_ssim_mean'))}"
        )
        if prefix == "ptq_runtime":
            mae_key = "ptq_runtime_vs_ptq_mae_mean"
            sqnr_key = "ptq_runtime_vs_ptq_sqnr_mean"
            if mae_key in aggregate:
                summary += (
                    f" vs_ptq_mae={format_metric(aggregate.get(mae_key))}"
                    f" vs_ptq_sqnr={format_metric(aggregate.get(sqnr_key))}"
                )
            print(summary)
            continue
        if prefix == "qat_runtime":
            mae_key = "qat_runtime_vs_qat_mae_mean"
            sqnr_key = "qat_runtime_vs_qat_sqnr_mean"
            if mae_key in aggregate:
                summary += (
                    f" vs_qat_mae={format_metric(aggregate.get(mae_key))}"
                    f" vs_qat_sqnr={format_metric(aggregate.get(sqnr_key))}"
                )
            print(summary)
            continue
        mae_key = f"{prefix}_vs_eager_mae_mean"
        sqnr_key = f"{prefix}_vs_eager_sqnr_mean"
        if mae_key in aggregate:
            summary += (
                f" vs_eager_mae={format_metric(aggregate.get(mae_key))}"
                f" vs_eager_sqnr={format_metric(aggregate.get(sqnr_key))}"
            )
        print(summary)
    runtime_warnings = cast(list[str], aggregate.get("runtime_warnings", []))
    if runtime_warnings:
        print("runtime_warnings:")
        for warning in runtime_warnings:
            print(f"  - {warning}")


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=args.log_level, force=True)
    logging.getLogger("executorch.backends.arm").setLevel(args.log_level)
    validate_args(args)

    triples = load_requested_triples(args)
    source = data_source(triples)
    print(
        f"Loaded {len(triples)} "
        f"{'random samples' if source == 'random' else 'frame triples'}."
    )
    print(f"Input shape: 1x3x{args.height}x{args.width}")
    print(f"Mode: {args.mode}")
    print(f"IO quantization: {args.io_quantization}")
    print(f"Data source: {source}")

    model = load_rife_model(args.model_root, args.checkpoint, args.model_class)
    configure_rife_vgf()
    eager_channels_last_model = clone_model(model, channels_last=True)
    eager_pruned_model = None
    if args.prune_2_4:
        eager_pruned_model = clone_model(model)
        TwoOfFourPruner(eager_pruned_model, args.prune_2_4)
    ptq_model, qat_model, quantization_reports = build_requested_quantized_models(
        args,
        model,
        triples,
    )
    rows = evaluate_triples(
        args,
        triples,
        model,
        eager_channels_last_model,
        ptq_model,
        qat_model,
        eager_pruned_model=eager_pruned_model,
    )
    artifacts = export_requested_vgf_artifacts(args, triples, ptq_model, qat_model)
    reference_models = {
        name: reference_model
        for name, reference_model in (("ptq", ptq_model), ("qat", qat_model))
        if reference_model is not None
    }
    runtime_warnings = evaluate_runtime_artifacts(
        args,
        triples,
        artifacts,
        rows,
        reference_models,
    )
    aggregate = build_aggregate(args, rows, runtime_warnings)
    write_outputs(
        args,
        aggregate,
        rows,
        quantization_reports,
    )
    print_summary(aggregate)
    export_requested_vgf_artifacts(args, triples, ptq_model, qat_model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
