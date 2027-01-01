# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess  # nosec B404 - invokes the installed TOSA reference model
import sys
from importlib.metadata import distribution

import ml_dtypes
import numpy as np
import pytest
import torch
import tosa_tools.tosa_serializer as ts
from executorch.backends.arm.ao_ext.mxfp import (
    _quantize_tosa_reference,
    mxfp_str_to_dtype,
)
from tosa_tools.tosa_serializer.numpy_utils import load_npy

FORMATS = {
    "f4e2m1": (ts.ScaledDType.BS32_FP8UE8M0_FP4E2M1, ts.DType.FP4E2M1, 7.0),
    "fp6e2m3": (ts.ScaledDType.BS32_FP8UE8M0_FP6E2M3, ts.DType.FP6E2M3, 7.75),
    "fp6e3m2": (ts.ScaledDType.BS32_FP8UE8M0_FP6E3M2, ts.DType.FP6E3M2, 30.0),
    "f8e4m3": (ts.ScaledDType.BS32_FP8UE8M0_FP8E4M3, ts.DType.FP8E4M3, 464.0),
    "f8e5m2": (ts.ScaledDType.BS32_FP8UE8M0_FP8E5M2, ts.DType.FP8E5M2, 61440.0),
}


def _conversion_input(case, dtype, limit):
    if case == "independent_blocks":
        values = torch.linspace(-1, 1, 128).reshape(2, 64)
        values[:, 32:] *= 32
        return values.to(dtype)
    if case == "random_exponents":
        values = torch.rand(10, 64, generator=torch.Generator().manual_seed(0)) * 2 - 1
        exponents = torch.tensor([-149, -127, -126, -64, -1, 0, 1, 64, 120, 127])
        return torch.ldexp(values, exponents[:, None]).to(dtype)
    if case == "rounding_boundary":
        boundary = torch.tensor(limit, dtype=dtype)
        maxima = torch.stack(
            (
                torch.nextafter(boundary, torch.tensor(0.0, dtype=dtype)),
                boundary,
                torch.nextafter(boundary, torch.tensor(float("inf"), dtype=dtype)),
            )
        )
    elif case == "rounding_values":
        maxima = torch.tensor([0.5, 1.5, 2.5, 6.0, 6.5], dtype=dtype)
    elif case == "zero_and_nonfinite":
        maxima = torch.tensor(
            [0.0, -0.0, float("inf"), -float("inf"), float("nan")], dtype=dtype
        )
    elif case == "finite_extremes":
        smallest = torch.nextafter(
            torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)
        )
        maxima = torch.tensor(
            [smallest.item(), torch.finfo(dtype).tiny, torch.finfo(dtype).max],
            dtype=dtype,
        )
    else:
        raise ValueError(f"Unknown conversion case: {case}")
    values = maxima.float()[:, None] * torch.linspace(-1, 1, 64)[None, :]
    values[:, 0] = maxima.float()
    values[:, 32] = -maxima.float()
    return values.to(dtype)


def _reference_conversion(x, scaled_dtype, payload_dtype, tmp_path):
    graph = ts.TosaSerializer(str(tmp_path))
    block = graph.currRegion.currBasicBlock
    input_dtype = ts.DType.FP32 if x.dtype == torch.float32 else ts.DType.BF16
    block.addTensor("input", list(x.shape), input_dtype)
    block.addTensor("mx", list(x.shape), scaled_dtype)
    block.addInput("input")
    block.addOutput("mx")
    attr = ts.TosaSerializerAttribute()
    attr.CastAttribute()
    block.addOperator(ts.Op.CAST, ["input"], ["mx"], attr)
    (tmp_path / "test.tosa").write_bytes(graph.serialize())
    numpy_input = (
        x.float().numpy().astype(ml_dtypes.bfloat16)
        if x.dtype == torch.bfloat16
        else x.numpy()
    )
    np.save(tmp_path / "input.npy", numpy_input)
    executable = (
        "tosa_reference_model.exe"
        if sys.platform == "win32"
        else "tosa_reference_model"
    )
    binary = distribution("tosa-tools").locate_file(f"tosa_tools/bin/{executable}")
    result = subprocess.run(  # nosec B603 - installed tool and local test files
        [
            str(binary),
            "--tosa_file",
            str(tmp_path / "test.tosa"),
            "--ifm_name",
            "input",
            "--ifm_file",
            str(tmp_path / "input.npy"),
            "--ofm_name",
            "mx",
            "--ofm_file",
            str(tmp_path / "mx.npy"),
            "--output_dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = load_npy(str(tmp_path / "mx.npy"), payload_dtype).view(np.uint8)
    scales = load_npy(str(tmp_path / "mx_scale.npy"), ts.DType.FP8UE8M0).view(np.uint8)
    return payload, scales


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "noncontiguous", [False, True], ids=["contiguous", "noncontiguous"]
)
@pytest.mark.parametrize(
    "case",
    [
        "rounding_boundary",
        "rounding_values",
        "zero_and_nonfinite",
        "finite_extremes",
        "independent_blocks",
        "random_exponents",
    ],
)
def test_tosa_conversion_matches_reference_payloads_and_scales(
    fmt, dtype, noncontiguous, case, tmp_path
):
    scaled_dtype, payload_dtype, limit = FORMATS[fmt]
    x = _conversion_input(case, dtype, limit)
    if noncontiguous:
        x = x.reshape(-1, 2, 32).transpose(0, 1)
    reference_payload, reference_scales = _reference_conversion(
        x, scaled_dtype, payload_dtype, tmp_path
    )
    payload, scales = _quantize_tosa_reference(x, mxfp_str_to_dtype(fmt), 32)
    np.testing.assert_array_equal(scales.view(torch.uint8).numpy(), reference_scales)
    actual_payload = payload.view(torch.uint8).numpy()
    if fmt == "f4e2m1":
        actual_payload = np.stack(
            (actual_payload & 15, actual_payload >> 4), axis=-1
        ).reshape(x.shape)
    # A NaN scale makes the whole block NaN; its payload is unspecified.
    defined = np.repeat(reference_scales != 255, 32, axis=-1)
    np.testing.assert_array_equal(actual_payload[defined], reference_payload[defined])
