# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

from ..spec import ModelOptions

FLOW_BACKENDS = ("native", "portable", "xnnpack", "webgpu", "vulkan", "cuda", "mlx")


@dataclass(frozen=True)
class FlowLMOptions(ModelOptions):
    webgpu_compat_ops: bool = False

    def validate(self, backend: str) -> None:
        if self.webgpu_compat_ops and backend != "webgpu":
            raise ValueError("--webgpu-compat-ops requires --backend webgpu")

    def manifest_fields(self) -> dict[str, bool]:
        return {"webgpu_compat_ops": self.webgpu_compat_ops}

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--webgpu-compat-ops", action="store_true")
