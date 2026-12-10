# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Capture pinned Helion launches as ``mx.fast.metal_kernel`` specs, with Helion's API.

    spec = capture({"module": ..., "kernel": "attention_combine", "args": [...], "config": {...}})

The kernel is built at its pinned config (``helion.kernel(fn, backend="metal",
static_shapes=True, config=...)``), its launch recorded on MPS tensors of the
pinned shapes with ``helion.runtime.capture_metal_launches`` (nothing is
compiled or dispatched; contents do not matter), and arranged for MLX's
``mx.fast.metal_kernel`` by ``MetalLaunch.to_mlx``. The spec holds that
record unchanged.

Imported with Helion when a launch is captured (``tools/generate_cache_kernels.py``);
nothing here runs or times a kernel.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
from typing import Any, Dict, List, Sequence

import helion
import torch
from executorch.backends.mlx.helion.registry import dtype_name, DTYPES
from helion.runtime import capture_metal_launches, MetalLaunch

DEV = "mps"


@functools.cache
def helion_kernel(
    module: str, name: str, config: str, static_shapes: bool = True
) -> helion.Kernel:
    """``module.name`` as a Helion Metal kernel at ``config`` (JSON),
    compiled for exact shapes, or for dynamic ones (a shape-generic
    capture). A target names its kernels by module so that it imports no
    Helion."""
    fn = vars(importlib.import_module(module))[name]
    return helion.kernel(
        fn,
        backend="metal",
        static_shapes=static_shapes,
        config=helion.Config(**json.loads(config)),
    )


def placeholder_args(args: Sequence[Dict[str, Any]]) -> List[object]:
    """MPS tensors of the pinned shapes and dtypes, and the scalars' values."""
    out: List[object] = []
    for a in args:
        if "value" in a:
            out.append(a["value"])
        else:
            out.append(torch.zeros(a["shape"], dtype=DTYPES[a["dtype"]], device=DEV))
    return out


def record(launch: MetalLaunch) -> Dict[str, Any]:
    """``launch`` arranged for MLX, as a spec. The kernels write every element
    of their outputs, so MLX need not fill them first."""
    k = launch.to_mlx(init_value=None)
    return {
        "name": k.name,
        "header": k.header,
        "source": k.source,
        "input_names": list(k.input_names),
        "output_names": list(k.output_names),
        "output_shapes": [list(s) for s in k.output_shapes],
        "output_dtypes": [dtype_name(d) for d in k.output_dtypes],
        "grid": list(k.grid),
        "threadgroup": list(k.threadgroup),
        "init_value": k.init_value,
    }


def capture_launch(
    req: Dict[str, Any], args: Sequence[object], dynamic: bool = False
) -> MetalLaunch:
    """The one Metal launch of ``req``'s kernel at its config on ``args``;
    ``dynamic``, of the kernel compiled for dynamic shapes, whose
    ``to_mlx`` reads the sizes it does not specialize at run time
    (``MLXKernel.runtime_sizes``)."""
    config = json.dumps(req["config"], sort_keys=True)
    kernel = helion_kernel(
        req["module"], req["kernel"], config, static_shapes=not dynamic
    )
    launches = capture_metal_launches(kernel, args, helion.Config(**req["config"]))
    if len(launches) != 1:
        raise RuntimeError(
            f"{req['kernel']}: expected one Metal launch, captured {len(launches)}"
        )
    return launches[0]


def capture(req: Dict[str, Any]) -> Dict[str, Any]:
    """The spec of ``req``: one kernel, its arguments and its pinned config,
    and the kernel's parameter names, which ``req["args"]`` follow."""
    spec = record(capture_launch(req, placeholder_args(req["args"])))
    fn = vars(importlib.import_module(req["module"]))[req["kernel"]]
    return {**spec, "params": list(inspect.signature(fn).parameters)}
