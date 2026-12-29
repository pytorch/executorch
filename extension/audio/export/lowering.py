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
from executorch.export import export, ExportRecipe, ExportSession, LoweringRecipe
from executorch.extension.export_util.recipes import (
    get_backend_recipe,
    method_partitioners,
)

from .adapter import AudioExportBundle
from .package import delegation_summary, LoweredAudio
from .quantization import (
    inspect_quantization,
    inspect_weights,
    QuantizedAudio,
    RecipeScope,
    Scope,
)
from .recipe_scope import scoped_recipe
from .verification import record_test_vectors


@dataclass(frozen=True)
class CapturedAudio:
    source: AudioExportBundle | QuantizedAudio
    programs: dict[str, torch.export.ExportedProgram]


@torch.no_grad()
def capture(source: AudioExportBundle | QuantizedAudio) -> CapturedAudio:
    bundle = source.bundle if isinstance(source, QuantizedAudio) else source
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
    dynamic = set(dynamic) | {
        name
        for name, weights in observed.items()
        if any(info.activation == "dynamic_int8" for info in weights.values())
    }
    parts = method_partitioners(
        bundle.target.backend, bundle.methods.keys(), partitioners, dynamic
    )
    for name, method in bundle.methods.items():
        if method.portable:
            parts[name] = []
    return parts


def build_audio_recipe(
    bundle: AudioExportBundle,
    observed=None,
    *,
    recipe: ExportRecipe | None = None,
    synthetic: bool = False,
    annotations=None,
    scope: Scope = RecipeScope.whole_method,
    calibration_inputs=None,
) -> ExportRecipe:
    skip_dim_order = recipe is None or bundle.skip_dim_order
    if recipe is None:
        recipe = get_backend_recipe(
            bundle.target.backend,
            {name: method.is_dynamic for name, method in bundle.methods.items()},
        )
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
    if skip_dim_order:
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
    metadata["model"] = bundle.name
    description = {
        **deepcopy(bundle.manifest_extra),
        "backend": bundle.target.backend,
        "constants": metadata,
        "methods": {
            name: deepcopy(m.io_contract) for name, m in bundle.methods.items()
        },
    }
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
        recipe = build_audio_recipe(
            bundle,
            observed,
            recipe=export_recipe,
            synthetic=allow_synthetic_calibration,
            annotations=pt2e,
            scope=scope,
            calibration_inputs=calibration_inputs,
        )
        artifact = _lower_pte(
            replace(bundle, metadata=metadata), recipe, programs, observed
        )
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
        # PT2E passes and pre-trace hooks can mutate the caller's weights.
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
