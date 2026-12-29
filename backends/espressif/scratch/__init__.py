# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Protocol

from executorch.backends.espressif.target import EspKernelMode, EspTarget


class ScratchQuery(Protocol):
    """ESP-NN workspace sizes in bytes; None means unsupported sizing bounds.

    Dimension tuples are (width, height, channels). Stride and padding are
    (width, height). Import and unexpected sizing failures raise exceptions.
    """

    def conv2d_scratch_size(
        self,
        input_dims: tuple[int, int, int],
        filter_dims: tuple[int, int, int],
        output_dims: tuple[int, int, int],
        stride: tuple[int, int],
        padding: tuple[int, int],
    ) -> int | None: ...

    def depthwise_conv2d_scratch_size(
        self,
        input_dims: tuple[int, int, int],
        filter_dims: tuple[int, int, int],
        output_dims: tuple[int, int, int],
        stride: tuple[int, int],
        padding: tuple[int, int],
        channel_multiplier: int,
    ) -> int | None: ...

    def softmax_scratch_size(self, width: int, height: int) -> int | None: ...

    def mean_scratch_size(
        self, height: int, width: int, channels: int
    ) -> int | None: ...

    def hard_swish_scratch_size(self) -> int | None: ...

    def fc_batch_scratch_size(
        self, batches: int, row_len: int, out_ch: int
    ) -> int | None: ...

    def logistic_scratch_size(self) -> int | None: ...


def get_scratch_queries(target: EspTarget, kernel_mode: EspKernelMode) -> ScratchQuery:
    """Create the scratch query implementation selected by the device configuration."""
    target = EspTarget(target)
    kernel_mode = EspKernelMode(kernel_mode)
    try:
        if kernel_mode == EspKernelMode.ANSI:
            from executorch.backends.espressif._esp_nn_scratch_ansi import (
                ScratchQuery as NativeScratchQuery,
            )
        elif target == EspTarget.ESP32S3:
            from executorch.backends.espressif._esp_nn_scratch_esp32s3 import (
                ScratchQuery as NativeScratchQuery,
            )
        elif target in (EspTarget.ESP32P4, EspTarget.ESP32S31):
            from executorch.backends.espressif._esp_nn_scratch_riscv_pie import (
                ScratchQuery as NativeScratchQuery,
            )
        elif target == EspTarget.ESP32:
            from executorch.backends.espressif._esp_nn_scratch_esp32 import (
                ScratchQuery as NativeScratchQuery,
            )
        else:
            from executorch.backends.espressif._esp_nn_scratch_generic import (
                ScratchQuery as NativeScratchQuery,
            )
    except ImportError as error:
        raise ImportError(
            f"Cannot load ESP-NN scratch queries for {target.value}/{kernel_mode.value}. "
            "Rebuild ExecuTorch with EXECUTORCH_BUILD_ESP_NN_PYBINDS=ON."
        ) from error
    return NativeScratchQuery()
