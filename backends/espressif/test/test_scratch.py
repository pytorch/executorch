# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import builtins
import subprocess
import sys

import pytest
from executorch.backends.espressif.scratch import get_scratch_queries
from executorch.backends.espressif.target import EspKernelMode, EspTarget


@pytest.mark.parametrize("target", list(EspTarget))
@pytest.mark.parametrize("kernel_mode", list(EspKernelMode))
def test_vendor_scratch_queries(target, kernel_mode):
    queries = get_scratch_queries(target, kernel_mode)
    if kernel_mode == EspKernelMode.ANSI:
        profile = "ansi"
    elif target == EspTarget.ESP32S3:
        profile = "esp32s3"
    elif target in (EspTarget.ESP32P4, EspTarget.ESP32S31):
        profile = "riscv_pie"
    else:
        profile = "generic"
    assert (
        type(queries).__module__
        == f"executorch.backends.espressif._esp_nn_scratch_{profile}"
    )
    conv_args = {
        "input_dims": (11, 7, 16),
        "filter_dims": (3, 2, 16),
        "output_dims": (6, 4, 32),
        "stride": (2, 2),
        "padding": (1, 1),
    }
    sizes = (
        queries.conv2d_scratch_size(**conv_args),
        queries.depthwise_conv2d_scratch_size(**conv_args, channel_multiplier=2),
        queries.softmax_scratch_size(width=32, height=8),
        queries.mean_scratch_size(height=8, width=8, channels=16),
        queries.hard_swish_scratch_size(),
        queries.fc_batch_scratch_size(batches=8, row_len=16, out_ch=32),
        queries.logistic_scratch_size(),
    )
    assert all(type(size) is int and 0 <= size < 2**31 for size in sizes)


@pytest.mark.parametrize("dimension", ["row_len", "out_ch"])
@pytest.mark.parametrize("value", [-1, 0, 65536])
def test_fc_dimension_bounds(dimension, value):
    queries = get_scratch_queries(EspTarget.ESP32S3, EspKernelMode.OPTIMIZED)
    args = {"batches": 8, "row_len": 16, "out_ch": 32}
    args[dimension] = value
    assert queries.fc_batch_scratch_size(**args) is None


@pytest.fixture(
    params=[
        (EspTarget.ESP32S3, EspKernelMode.OPTIMIZED),
        (EspTarget.ESP32P4, EspKernelMode.OPTIMIZED),
        (EspTarget.ESP32, EspKernelMode.OPTIMIZED),
        (EspTarget.ESP32S3, EspKernelMode.ANSI),
    ],
    ids=["s3", "pie", "generic", "ansi"],
)
def scratch_queries(request):
    return get_scratch_queries(*request.param)


@pytest.mark.parametrize("depthwise", [False, True], ids=["conv", "depthwise"])
@pytest.mark.parametrize(
    "argument,value",
    [
        (argument, value)
        for argument in ("input_dims", "filter_dims", "output_dims", "stride")
        for value in (-1, 0, 65536)
    ]
    + [("padding", -1), ("padding", 65536)],
)
def test_convolution_dimension_bounds(scratch_queries, depthwise, argument, value):
    args = {
        "input_dims": (8, 8, 3),
        "filter_dims": (1, 1, 3),
        "output_dims": (8, 8, 16),
        "stride": (1, 1),
        "padding": (0, 0),
    }
    query = scratch_queries.conv2d_scratch_size
    if depthwise:
        query = scratch_queries.depthwise_conv2d_scratch_size
        args["output_dims"] = (8, 8, 3)
        args["channel_multiplier"] = 1
    for axis in range(len(args[argument])):
        invalid = list(args[argument])
        invalid[axis] = value
        assert query(**{**args, argument: tuple(invalid)}) is None


def test_convolution_dimension_boundaries(scratch_queries):
    sizes = (
        scratch_queries.conv2d_scratch_size(
            input_dims=(65535, 1, 1),
            filter_dims=(1, 1, 1),
            output_dims=(65535, 1, 1),
            stride=(1, 1),
            padding=(0, 0),
        ),
        scratch_queries.depthwise_conv2d_scratch_size(
            input_dims=(1, 1, 1),
            filter_dims=(1, 1, 1),
            output_dims=(1, 1, 65535),
            stride=(1, 1),
            padding=(0, 0),
            channel_multiplier=65535,
        ),
    )
    assert all(type(size) is int and 0 <= size < 2**31 for size in sizes)


@pytest.mark.parametrize("depthwise", [False, True], ids=["conv", "depthwise"])
@pytest.mark.parametrize(
    "input_dims,filter_dims,output_dims,stride,padding",
    [
        ((32766, 32766, 2), (2, 2, 2), (32767, 32767, 1), (1, 1), (1, 1)),
        ((65534, 65534, 1), (2, 2, 1), (65535, 65535, 1), (1, 1), (1, 1)),
        ((1, 1, 16), (65535, 65535, 16), (1, 1, 16), (1, 1), (0, 0)),
        ((1, 1, 1), (2, 2, 1), (65535, 65535, 1), (65535, 65535), (0, 0)),
    ],
    ids=["negative_size", "positive_wrapped_size", "filter_product", "coordinates"],
)
def test_convolution_arithmetic_bounds(
    scratch_queries, depthwise, input_dims, filter_dims, output_dims, stride, padding
):
    args = {
        "input_dims": input_dims,
        "filter_dims": filter_dims,
        "output_dims": output_dims,
        "stride": stride,
        "padding": padding,
    }
    query = scratch_queries.conv2d_scratch_size
    if depthwise:
        query = scratch_queries.depthwise_conv2d_scratch_size
        args["channel_multiplier"] = 1
    assert query(**args) is None


@pytest.mark.parametrize("width", [2**29, 2**30])
def test_softmax_arithmetic_bounds(scratch_queries, width):
    assert scratch_queries.softmax_scratch_size(width=width, height=1) is None


@pytest.mark.parametrize("value", [-1, 0])
def test_scalar_dimension_bounds(scratch_queries, value):
    assert scratch_queries.softmax_scratch_size(width=value, height=1) is None
    assert scratch_queries.softmax_scratch_size(width=1, height=value) is None
    for axis in range(3):
        dims = [1, 1, 1]
        dims[axis] = value
        assert scratch_queries.mean_scratch_size(*dims) is None
    assert (
        scratch_queries.fc_batch_scratch_size(batches=value, row_len=16, out_ch=32)
        is None
    )


def test_fc_arithmetic_bounds(scratch_queries):
    assert (
        scratch_queries.fc_batch_scratch_size(batches=1, row_len=65535, out_ch=32768)
        is None
    )


def test_fc_large_batch_dimension(scratch_queries):
    assert 0 <= scratch_queries.fc_batch_scratch_size(65536, 16, 32) < 2**31


@pytest.mark.parametrize("value", [-1, 0, 65536])
def test_depthwise_multiplier_bounds(scratch_queries, value):
    assert (
        scratch_queries.depthwise_conv2d_scratch_size(
            input_dims=(8, 8, 3),
            filter_dims=(1, 1, 3),
            output_dims=(8, 8, 3),
            stride=(1, 1),
            padding=(0, 0),
            channel_multiplier=value,
        )
        is None
    )


def test_missing_binding(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "executorch.backends.espressif._esp_nn_scratch_esp32s3", None
    )
    with pytest.raises(
        ImportError, match="EXECUTORCH_BUILD_ESP_NN_PYBINDS=ON"
    ) as exc_info:
        get_scratch_queries(EspTarget.ESP32S3, EspKernelMode.OPTIMIZED)
    assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)


def test_stale_binding(monkeypatch):
    queries = get_scratch_queries(EspTarget.ESP32S3, EspKernelMode.OPTIMIZED)
    monkeypatch.delattr(sys.modules[type(queries).__module__], "ScratchQuery")
    with pytest.raises(ImportError, match="EXECUTORCH_BUILD_ESP_NN_PYBINDS=ON"):
        get_scratch_queries(EspTarget.ESP32S3, EspKernelMode.OPTIMIZED)


def test_import_without_sizing_bindings():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for profile in ('esp32s3', 'riscv_pie', 'generic', 'ansi'):
    sys.modules[f'executorch.backends.espressif._esp_nn_scratch_{profile}'] = None
from executorch.backends.espressif import get_esp_fused_quant_recipe
from executorch.backends.espressif.passes import EspPassManager
get_esp_fused_quant_recipe()
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "error",
    [
        ImportError("undefined symbol: esp_nn_get_conv_scratch_size_esp32s3"),
        ModuleNotFoundError("missing dependency", name="binding_dependency"),
    ],
)
def test_broken_binding_propagates_error(monkeypatch, error):
    original_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "executorch.backends.espressif._esp_nn_scratch_esp32s3":
            raise error
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    with pytest.raises(
        ImportError, match="EXECUTORCH_BUILD_ESP_NN_PYBINDS=ON"
    ) as exc_info:
        get_scratch_queries(EspTarget.ESP32S3, EspKernelMode.OPTIMIZED)
    assert exc_info.value.__cause__ is error


def test_invalid_kernel_mode():
    with pytest.raises(ValueError, match="EspKernelMode"):
        get_scratch_queries(EspTarget.ESP32S3, "unknown")


def test_invalid_target():
    with pytest.raises(ValueError, match="EspTarget"):
        get_scratch_queries("unknown", EspKernelMode.OPTIMIZED)
