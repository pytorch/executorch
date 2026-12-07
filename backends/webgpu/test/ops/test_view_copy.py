# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`aten.view_copy.default` module + configs for the WebGPU op-test framework.

`ViewModule` + `CONFIGS` are imported by `cases.py` to drive the declarative
op-test suite. `ViewCopyTest` is the export-delegation
smoke test.
"""

import unittest

import torch

from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.exir import to_edge_transform_and_lower

# name -> (input_shape, view_fn)
CONFIGS = {
    "reshape": ((2, 3, 4), lambda x: x.reshape(6, 4)),
    "flatten": ((2, 3, 4), lambda x: x.reshape(-1)),
    "reshape4d": ((2, 3, 4), lambda x: x.reshape(1, 2, 3, 4)),
}


# name -> (bool input shape, view_fn): 1-byte elements, including numels that
# are not a multiple of 4 (bool storage is byte-packed and padded to 4 bytes).
BOOL_CONFIGS = {
    "view_odd_numel": ((3, 5), lambda x: x.reshape(5, 3)),
    "unsqueeze_odd_numel": ((3, 5), lambda x: x.unsqueeze(-1)),
    "squeeze": ((1, 7, 1), lambda x: x.squeeze(0)),
    "clone": ((2, 9), lambda x: x.clone()),
}


def bool_input(shape) -> torch.Tensor:
    """Deterministic bool pattern (every third element True)."""
    n = 1
    for d in shape:
        n *= d
    return (torch.arange(n) % 3 == 0).reshape(shape)


class ViewModule(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


def _det_input(shape):
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, dtype=torch.float32)


def _export(fn, x: torch.Tensor):
    ep = torch.export.export(ViewModule(fn).eval(), (x,))
    return to_edge_transform_and_lower(
        ep, partitioner=[VulkanPartitioner()]
    ).to_executorch()


def _delegated(et) -> bool:
    return any(
        d.id == "VulkanBackend"
        for plan in et.executorch_program.execution_plan
        for d in plan.delegates
    )


class ViewCopyTest(unittest.TestCase):
    def test_export_delegates(self) -> None:
        for name, (shape, fn) in CONFIGS.items():
            with self.subTest(name=name):
                et = _export(fn, _det_input(shape))
                self.assertTrue(
                    _delegated(et),
                    f"Expected a VulkanBackend delegate (view_copy {name})",
                )
