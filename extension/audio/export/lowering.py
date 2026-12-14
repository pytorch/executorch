# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig
from executorch.exir.native import SampleSet, to_native
from executorch.exir.passes import MemoryPlanningPass
from executorch.export import (
    ExportRecipe,
    ExportSession,
    LoweringRecipe,
    export,
)

from .adapter import AudioExportBundle
from .package import LoweredAudio, delegation_summary
from .verification import record_test_vectors
from .quantization import (
    QuantizedAudio,
    RecipeScope,
    Scope,
    inspect_quantization,
    inspect_weights,
)
from .recipe_scope import scoped_recipe


@dataclass(frozen=True)
class CapturedAudio:
    source: AudioExportBundle | QuantizedAudio
    programs: dict[str, torch.export.ExportedProgram]


@torch.no_grad()
def capture(source: AudioExportBundle | QuantizedAudio) -> CapturedAudio:
    bundle = source.bundle if isinstance(source, QuantizedAudio) else source
    # Freeze the declarations that accompany these graphs. Tensor storage stays shared.
    bundle = replace(
        bundle,
        methods={
            name: replace(
                method,
                io_contract=deepcopy(method.io_contract),
                dynamic_shapes=deepcopy(method.dynamic_shapes),
            )
            for name, method in bundle.methods.items()
        },
        metadata=deepcopy(bundle.metadata),
        manifest_extra=deepcopy(bundle.manifest_extra),
        constant_tensors=bundle.constant_tensors.copy(),
    )
    source = (
        replace(source, bundle=bundle, method_quant=deepcopy(source.method_quant))
        if isinstance(source, QuantizedAudio)
        else bundle
    )
    return CapturedAudio(
        source,
        {
            name: torch.export.export(
                method.module,
                method.example_inputs,
                dynamic_shapes=method.dynamic_shapes,
                strict=bundle.strict,
            )
            for name, method in bundle.methods.items()
        },
    )


def _method_partitioners(bundle, partitioners, observed, dynamic=()):
    if isinstance(partitioners, dict):
        unknown = partitioners.keys() - bundle.methods.keys()
        if unknown:
            raise ValueError(f"Unknown partitioner methods: {sorted(unknown)}")
        parts = {n: list(partitioners.get(n, ())) for n in bundle.methods}
    else:
        parts = {n: list(partitioners or ()) for n in bundle.methods}
    dynamic = set(dynamic) | {
        name
        for name, weights in observed.items()
        if any(info.activation == "dynamic_int8" for info in weights.values())
    }
    if bundle.target.backend == "xnnpack" and dynamic:
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackDynamicallyQuantizedPartitioner,
        )

        for name in dynamic:
            if not any(
                isinstance(p, XnnpackDynamicallyQuantizedPartitioner)
                for p in parts[name]
            ):
                parts[name].insert(0, XnnpackDynamicallyQuantizedPartitioner())
    for name, method in bundle.methods.items():
        if method.portable:
            parts[name] = []
    return parts


def build_audio_recipe(bundle: AudioExportBundle, observed=None) -> ExportRecipe:
    backend = bundle.target.backend
    methods = bundle.methods
    edge_passes = None
    aten_passes = None
    if backend == "portable":
        parts = {m: [] for m in methods}
    elif backend == "xnnpack":
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackPartitioner,
        )

        parts = {m: [XnnpackPartitioner()] for m in methods}
    elif backend in ("vulkan", "webgpu"):
        if backend == "vulkan":
            from executorch.backends.vulkan.partitioner.vulkan_partitioner import (
                VulkanPartitioner as Partitioner,
            )
        else:
            from executorch.backends.webgpu.partitioner import (
                WebGPUPartitioner as Partitioner,
            )
        parts = {}
        for m in methods:
            options = {"force_fp16": False}
            if methods[m].is_dynamic:
                options["require_dynamic_shapes"] = True
            parts[m] = [Partitioner(compile_options=options)]
    elif backend == "cuda":
        from executorch.backends.cuda.cuda_backend import CudaBackend
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from torch._inductor.decomposition import conv1d_to_conv2d

        parts = {
            m: [CudaPartitioner([CudaBackend.generate_method_name_compile_spec(m)])]
            for m in methods
        }
        aten_passes = [
            lambda name, ep: ep.run_decompositions(
                {torch.ops.aten.conv1d.default: conv1d_to_conv2d}
            )
        ]
    elif backend == "mlx":
        from executorch.backends.mlx.partitioner import MLXPartitioner
        from executorch.backends.mlx.passes import get_default_passes

        parts = {m: [MLXPartitioner()] for m in methods}
        edge_passes = [lambda name, ep: get_default_passes()]
    else:
        raise ValueError(f"Supply an ExportRecipe for backend {backend!r}")
    return ExportRecipe(
        strict=bundle.strict,
        aten_transform_passes=aten_passes,
        lowering_recipe=LoweringRecipe(
            partitioners=_method_partitioners(bundle, parts, observed or {}),
            edge_transform_passes=edge_passes,
            edge_compile_config=EdgeCompileConfig(
                _check_ir_validity=False, _skip_dim_order=True
            ),
        ),
        executorch_backend_config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
        ),
    )


def _audio_recipe(
    bundle: AudioExportBundle,
    recipe: ExportRecipe,
    synthetic: bool = False,
    annotations=None,
    *,
    scope: Scope = RecipeScope.whole_method,
    observed=None,
    calibration_inputs=None,
) -> ExportRecipe:
    quantization = recipe.quantization_recipe
    dynamic = ()
    if quantization is not None and (
        quantization.quantizers or quantization.ao_quantization_configs
    ):
        quantization, dynamic = scoped_recipe(
            bundle,
            quantization,
            synthetic,
            {} if annotations is None else annotations,
            scope,
            observed or {},
            calibration_inputs,
        )
    lowering = recipe.lowering_recipe or LoweringRecipe()
    parts = _method_partitioners(bundle, lowering.partitioners, observed or {}, dynamic)
    edge = lowering.edge_compile_config
    backend_config = recipe.executorch_backend_config
    if bundle.skip_dim_order:
        edge = replace(
            edge or EdgeCompileConfig(), _skip_dim_order=True, _check_ir_validity=False
        )
        backend_config = backend_config or ExecutorchBackendConfig()
        planner = backend_config.memory_planning_pass
        if isinstance(planner, MemoryPlanningPass):
            planner = copy(planner)
            planner.alloc_graph_input = False
            backend_config = replace(backend_config, memory_planning_pass=planner)
    return replace(
        recipe,
        quantization_recipe=quantization,
        strict=bundle.strict,
        lowering_recipe=replace(lowering, partitioners=parts, edge_compile_config=edge),
        executorch_backend_config=backend_config,
    )


def lower(
    source: AudioExportBundle | QuantizedAudio | CapturedAudio,
    export_recipe: ExportRecipe | None = None,
    *,
    allow_synthetic_calibration: bool = False,
    scope: Scope = RecipeScope.whole_method,
    calibration_inputs=None,
    assets_dir: Path | None = None,
    with_test_vectors: bool = False,
    test_vectors: dict[str, SampleSet] | None = None,
    annotations: dict | None = None,
) -> LoweredAudio:
    programs = None
    if isinstance(source, CapturedAudio):
        programs, source = source.programs, source.source
    if isinstance(source, QuantizedAudio):
        bundle, observed = source.bundle, deepcopy(source.method_quant)
    else:
        bundle, observed = source, inspect_quantization(source)
    vectors = dict(test_vectors or {})
    if with_test_vectors:
        if "examples" in vectors:
            raise ValueError("Generated test vectors use the set name 'examples'")
        vectors["examples"] = record_test_vectors(bundle)
    metadata = deepcopy(bundle.metadata)
    description = {
        **deepcopy(bundle.manifest_extra),
        "backend": bundle.target.backend,
        "constants": metadata,
        "methods": {
            name: deepcopy(m.io_contract) for name, m in bundle.methods.items()
        },
    }
    if "format_version" in metadata:
        description["format_version"] = metadata["format_version"]
    if scope is not RecipeScope.whole_method and not (
        export_recipe
        and export_recipe.quantization_recipe
        and (
            export_recipe.quantization_recipe.quantizers
            or export_recipe.quantization_recipe.ao_quantization_configs
        )
    ):
        raise ValueError(
            "Lowering with a quantization scope requires a quantized export recipe"
        )
    if (
        programs is not None
        and export_recipe is not None
        and export_recipe.quantization_recipe
    ):
        raise ValueError("Apply recipe quantization to eager modules before capture")
    pt2e = {}
    if bundle.target.runtime == "ptn":
        if export_recipe is not None or bundle.constant_tensors:
            raise ValueError("Native export requires JSON metadata and uses to_native")
        artifact = to_native(
            capture(source).programs if programs is None else programs,
            metadata=metadata,
        )
    else:
        if annotations is not None:
            raise ValueError("Annotations require Native export")
        recipe = (
            _audio_recipe(
                bundle,
                export_recipe,
                allow_synthetic_calibration,
                pt2e,
                scope=scope,
                observed=observed,
                calibration_inputs=calibration_inputs,
            )
            if export_recipe is not None
            else build_audio_recipe(bundle, observed)
        )
        artifact = _lower_pte(bundle, recipe, programs, observed)
        description["delegation"] = delegation_summary(artifact)
    if observed:
        description["method_quant"] = {
            name: {
                path: {**asdict(info), "stage": "eager"}
                for path, info in weights.items()
            }
            for name, weights in observed.items()
            if weights
        }
    if any(pt2e.values()):
        description["pt2e_annotations"] = {
            name: {path: asdict(info) for path, info in entries.items()}
            for name, entries in pt2e.items()
            if entries
        }
    return LoweredAudio(
        artifact,
        bundle.name,
        description,
        bundle.assets,
        Path(assets_dir).absolute() if assets_dir is not None else None,
        vectors,
        deepcopy(annotations),
    )


def _lower_pte(bundle, recipe, programs, observed) -> ExportSession:
    models = bundle.modules if programs is None else programs
    quantization = recipe.quantization_recipe
    if programs is None:
        # PT2E calibration and user hooks can write through captured parameters.
        if recipe.pre_trace_hooks or (quantization and quantization.quantizers):
            models = {
                name: (
                    deepcopy(module)
                    if recipe.pre_trace_hooks or name in quantization.method_names
                    else module
                )
                for name, module in models.items()
            }
        if recipe.source_transform_in_place:
            recipe = replace(recipe, source_transform_in_place=False)
        if (
            (quantization and quantization.ao_quantization_configs)
            or recipe.source_transform_passes
            or recipe.pre_trace_hooks
        ):

            def record_weight_layouts(name, module):
                weights = {}
                inspect_weights(module, weights)
                if weights:
                    observed[name] = weights
                else:
                    observed.pop(name, None)

            recipe = replace(
                recipe,
                pre_trace_hooks=[
                    *(recipe.pre_trace_hooks or ()),
                    record_weight_layouts,
                ],
            )
    return export(
        models,
        example_inputs={
            name: [method.example_inputs] for name, method in bundle.methods.items()
        },
        dynamic_shapes={
            name: method.dynamic_shapes for name, method in bundle.methods.items()
        },
        constant_methods={**bundle.metadata, **bundle.constant_tensors},
        export_recipe=recipe,
        name=bundle.name,
    )
