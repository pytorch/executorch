# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion-generated Metal kernels in the MLX backend.

A ``HelionTarget`` (``registry.py``) pins, for one chip, the Helion variants
chosen offline by the pin tool: for each of the backend's interface ops
(``interfaces.py``), the calls where Helion beat the MLX ops, and the exact
launches, with their wiring, that compute them. A target is registered under
its name, usually by importing its module::

    register_helion_target(MY_TARGET)

``tools/generate_cache_kernels.py`` builds a target's off-graph cache
attention chains into the runtime (README.md).
"""

from executorch.backends.mlx.helion.registry import (
    Arg,
    Dim,
    helion_target,
    HelionOp,
    HelionTarget,
    IntRange,
    KernelRef,
    Output,
    PinnedLaunch,
    Positions,
    register_helion_target,
    TensorSpec,
    Variant,
    View,
)

__all__ = [
    "Arg",
    "Dim",
    "Output",
    "Positions",
    "IntRange",
    "View",
    "HelionOp",
    "HelionTarget",
    "KernelRef",
    "PinnedLaunch",
    "TensorSpec",
    "Variant",
    "helion_target",
    "register_helion_target",
]
