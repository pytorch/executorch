# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""int32 programs that the WebGPU backend must refuse at load.

Their kernels compute in fp32 and int32 has the same element size, so without a
dtype check the operands would be misread. WebGPUPartitioner keeps these ops on
CPU; VulkanPartitioner still delegates them, so it exports the fixtures.
"""

import os

import torch

INT32_NEGATIVE = {
    "add": lambda x: x + x,
    "sub": lambda x: x - x.flip(0),
    "mul": lambda x: x * x,
    "constant_pad_nd": lambda x: torch.nn.functional.pad(x, (1, 1), value=5),
}


class _Module(torch.nn.Module):
    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


def export_int32_negative(out_dir: str) -> None:
    """Export the INT32_NEGATIVE programs as int32_<op>.pte."""
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import (
        VulkanPartitioner,
    )
    from executorch.exir import to_edge_transform_and_lower

    os.makedirs(out_dir, exist_ok=True)
    for name, fn in INT32_NEGATIVE.items():
        x = torch.arange(1, 33, dtype=torch.int32).reshape(4, 8)
        et_program = to_edge_transform_and_lower(
            torch.export.export(_Module(fn), (x,)), partitioner=[VulkanPartitioner()]
        ).to_executorch()
        if not any(
            d.id == "VulkanBackend"
            for plan in et_program.executorch_program.execution_plan
            for d in plan.delegates
        ):
            raise RuntimeError(f"{name}: expected VulkanBackend delegation")
        with open(os.path.join(out_dir, f"int32_{name}.pte"), "wb") as f:
            f.write(et_program.buffer)
        print(f"Exported int32_{name}.pte")
