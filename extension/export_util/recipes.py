# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Collection, Mapping

import torch
from executorch.export import ExportRecipe, LoweringRecipe

from .cuda_partitioner import get_cuda_partitioner
from .mlx_partitioner import get_mlx_lowering_factories
from .partitioner import get_vulkan_partitioner, with_xnnpack_dynamic_quant


def get_backend_recipe(
    backend: str, dynamic_shapes: Mapping[str, bool]
) -> ExportRecipe:
    """Build a PTE recipe for the named methods and their dynamic shape requirements."""
    if backend == "xnnpack":
        from executorch.backends.xnnpack.recipes import XNNPackRecipeType

        return ExportRecipe.get_recipe(XNNPackRecipeType.FP32)

    edge_passes = None
    aten_passes = None
    if backend == "portable":
        parts = {}
    elif backend == "vulkan":
        parts = {
            name: [get_vulkan_partitioner(enable_dynamic_shape=dynamic)]
            for name, dynamic in dynamic_shapes.items()
        }
    elif backend == "webgpu":
        from executorch.backends.webgpu.partitioner import WebGPUPartitioner

        parts = {}
        for name, dynamic in dynamic_shapes.items():
            options = {"force_fp16": False}
            if dynamic:
                options["require_dynamic_shapes"] = True
            parts[name] = [WebGPUPartitioner(compile_options=options)]
    elif backend == "cuda":
        from torch._inductor.decomposition import conv1d_to_conv2d

        parts = {name: [get_cuda_partitioner(name)] for name in dynamic_shapes}
        aten_passes = [
            lambda name, ep: ep.run_decompositions(
                {torch.ops.aten.conv1d.default: conv1d_to_conv2d}
            )
        ]
    elif backend == "mlx":
        make_partitioner, make_passes = get_mlx_lowering_factories()
        parts = {name: [make_partitioner()] for name in dynamic_shapes}
        edge_passes = [lambda name, ep: make_passes()]
    else:
        raise ValueError(f"Supply an ExportRecipe for backend {backend!r}")
    return ExportRecipe(
        aten_transform_passes=aten_passes,
        lowering_recipe=LoweringRecipe(
            partitioners=parts,
            edge_transform_passes=edge_passes,
        ),
    )


def method_partitioners(
    backend: str,
    methods: Collection[str],
    partitioners,
    dynamic_quantized: Collection[str],
):
    """Resolve shared or per-method partitioners without mutating a supplied recipe."""
    if isinstance(partitioners, dict):
        unknown = partitioners.keys() - set(methods)
        if unknown:
            raise ValueError(f"Unknown partitioner methods: {sorted(unknown)}")
        parts = {n: list(partitioners.get(n, ())) for n in methods}
    else:
        parts = {n: list(partitioners or ()) for n in methods}
    if backend == "xnnpack":
        for name in dynamic_quantized:
            parts[name] = with_xnnpack_dynamic_quant(parts[name])
    return parts
