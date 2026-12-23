# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025 Arm Limited and/or its affiliates.
# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable
from itertools import zip_longest
from typing import Any, Callable, Dict, List, Optional, Union

import torch
from executorch.devtools.backend_debug import get_delegation_info
from executorch.exir import EdgeCompileConfig, EdgeProgramManager, ExportedProgram
from executorch.exir.backend.backend_api import validation_disabled
from executorch.exir.program import to_edge, to_edge_transform_and_lower
from executorch.export.recipe import LoweringRecipe, QuantizationRecipe
from executorch.export.types import StageType
from torch import nn
from torch._decomp import remove_decompositions
from torch._export.pass_base import PassType
from torch.fx.passes.infra.pass_manager import PassManager as GraphModulePassManager
from torchao.quantization import quantize_
from torchao.quantization.pt2e import (
    allow_exported_model_train_eval,
    move_exported_model_to_eval,
    move_exported_model_to_train,
)
from torchao.quantization.pt2e.quantize_pt2e import (
    convert_pt2e,
    prepare_pt2e,
    prepare_qat_pt2e,
)
from torchao.quantization.pt2e.quantizer import (
    ComposableQuantizer,
    Quantizer as TorchAOPT2EQuantizer,
)
from torchao.utils import unwrap_tensor_subclass


def _drop_empty(
    passes_by_method: Dict[str, List[PassType]],
) -> Dict[str, List[PassType]]:
    return {method: p for method, p in passes_by_method.items() if p}


def _apply_pre_trace_hooks(
    hooks: list[Callable[[str, nn.Module], None]] | None,
    method_name: str,
    model: nn.Module,
) -> None:
    for hook in hooks or []:
        hook(method_name, model)


class PipelineArtifact:
    def __init__(
        self,
        data: Any,
        context: Dict[str, Any],
    ) -> None:
        self.data = data
        self.context = context

    def add_context(self, key: str, value: Any) -> None:
        self.context[key] = value

    def get_context(self, key: str, default: Any = None) -> Any:
        return self.context.get(key, default)

    def copy_with_new_data(self, new_data: Any) -> "PipelineArtifact":
        return PipelineArtifact(data=new_data, context=self.context.copy())


class Stage(ABC):
    """
    Interface for a Stage in the ExecuTorch export pipeline.

    Each stage can be connected to other stages to form a pipeline.
    Each stage implements its own run method with specific parameter names.
    """

    def __init__(self) -> None:
        """
        Initialize the stage.
        """
        self._artifact = None
        self._artifact_released = False

    @property
    @abstractmethod
    def stage_type(self) -> "StageType":
        """
        Returns the type of this stage.
        """
        pass

    @property
    @abstractmethod
    def valid_predecessor_stages(self) -> List["StageType"]:
        """
        Returns the list of stage types that can come before this stage.
        """
        pass

    @property
    @abstractmethod
    def can_start_pipeline(self) -> bool:
        """
        Returns whether this stage can be the first stage in a pipeline.
        """
        pass

    @abstractmethod
    def run(self, artifact: PipelineArtifact) -> None:
        """
        Executes this stage with the given inputs.

        Each concrete stage class implements this method with specific parameter names.
        """
        pass

    def get_artifacts(self) -> "PipelineArtifact":
        if self._artifact is not None:
            self._artifact_released = False
            return self._artifact
        if self._artifact_released:
            raise RuntimeError(
                f"Stage: {self.__class__.__name__} artifact was released to free "
                "memory. Disable release_intermediate_artifacts to retain it."
            )
        raise RuntimeError(f"Stage: {self.__class__.__name__} not executed")

    def release_artifact(self) -> None:
        """
        Drop this stage's reference to its output.

        The pipeline holds the only other reference, so releasing both lets a
        stage's output be collected once the next stage has consumed it.
        Subclasses that retain their own references must extend this.
        """
        self._artifact = None
        self._artifact_released = True


class TorchExportStage(Stage):
    """
    Purpose: Export PyTorch model to ExportedProgram.
    """

    def __init__(
        self,
        aten_transform_passes: Optional[
            List[Callable[[str, ExportedProgram], ExportedProgram]]
        ] = None,
        strict=True,
        pre_trace_hooks: Optional[List[Callable[[str, nn.Module], None]]] = None,
    ) -> None:
        super().__init__()
        self._aten_transform_passes = aten_transform_passes
        self.strict = strict
        self._pre_trace_hooks = pre_trace_hooks

    @property
    def stage_type(self) -> str:
        return StageType.TORCH_EXPORT

    @property
    def valid_predecessor_stages(self) -> List["StageType"]:
        return [StageType.SOURCE_TRANSFORM, StageType.QUANTIZE]

    @property
    def can_start_pipeline(self) -> bool:
        return True

    def run(self, artifact: PipelineArtifact) -> None:
        models = artifact.data
        example_inputs = artifact.get_context("example_inputs")
        dynamic_shapes = artifact.get_context("dynamic_shapes", {})
        traced = artifact.get_context("pre_trace_hooks_applied", False)

        exported_programs = {}

        with torch.no_grad():
            for method_name, model in models.items():
                if method_name not in example_inputs:
                    raise ValueError(
                        f"Example inputs for method {method_name} not found."
                    )

                method_dynamic_shapes = dynamic_shapes.get(method_name)

                if traced is not True and not (traced and method_name in traced):
                    _apply_pre_trace_hooks(self._pre_trace_hooks, method_name, model)

                # Export the model
                exported_programs[method_name] = torch.export.export(
                    model,
                    example_inputs[method_name][0],
                    dynamic_shapes=method_dynamic_shapes,
                    strict=self.strict,
                )

                # Apply pre-edge transform passes if available
                for pass_ in self._aten_transform_passes or []:
                    if not callable(pass_):
                        raise ValueError(
                            "Aten transform passes must be a callable that can transform and return an exported program"
                        )
                    exported_programs[method_name] = pass_(
                        method_name, exported_programs[method_name]
                    )

        self._artifact = artifact.copy_with_new_data(exported_programs)


def _collect_delegation_info(
    edge_program_manager: EdgeProgramManager,
) -> Dict[str, Any]:
    """
    Delegation info for every method, keyed by method name.

    `EdgeProgramManager.exported_program()` defaults to `forward`, which raises
    KeyError for a multi-method program that has no method by that name.
    """
    return {
        name: get_delegation_info(
            edge_program_manager.exported_program(name).graph_module
        )
        for name in sorted(edge_program_manager.methods)
    }


def _add_delegation_info_context(
    artifact: PipelineArtifact, edge_program_manager: EdgeProgramManager
) -> None:
    by_method = _collect_delegation_info(edge_program_manager)
    artifact.add_context("delegation_info_by_method", by_method)
    # `forward` when present, else the first method by name, so that
    # single-method callers keep seeing the value they always have.
    artifact.add_context(
        "delegation_info",
        by_method.get("forward", next(iter(by_method.values()), None)),
    )


class EdgeTransformAndLowerStage(Stage):
    """
    Second stage: Transform and lower to EdgeProgramManager.
    """

    def __init__(
        self,
        partitioners: Optional[Union[List[Any], Dict[str, List[Any]]]] = None,
        transform_passes: (
            None
            | List[
                Callable[
                    [str, ExportedProgram], List[PassType] | GraphModulePassManager
                ]
            ]
        ) = None,
        compile_config: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self._partitioners = partitioners
        self._transform_passes = transform_passes
        self._compile_config = compile_config

    @classmethod
    def from_recipe(
        cls, lowering_recipe: Optional["LoweringRecipe"]
    ) -> "EdgeTransformAndLowerStage":
        if lowering_recipe is None:
            return cls()

        return cls(
            partitioners=lowering_recipe.partitioners,
            transform_passes=lowering_recipe.edge_transform_passes,
            compile_config=lowering_recipe.edge_compile_config,
        )

    @property
    def stage_type(self) -> str:
        return StageType.TO_EDGE_TRANSFORM_AND_LOWER

    @property
    def valid_predecessor_stages(self) -> List["StageType"]:
        return [StageType.TORCH_EXPORT]

    @property
    def can_start_pipeline(self) -> bool:
        return True

    def run(self, artifact: PipelineArtifact) -> None:
        """
        Transform and lower to EdgeProgramManager.
        """
        exported_programs = artifact.data
        constant_methods = artifact.get_context("constant_methods")
        generate_etrecord = artifact.get_context("generate_etrecord", False)

        # Detect if any callable returns PassManager
        pass_manager = None
        transform_passes = defaultdict(list)
        for method_name, ep in exported_programs.items():
            # Resolve transform passes from callable
            for pass_callable in self._transform_passes or []:
                if not callable(pass_callable):
                    raise ValueError(
                        "Transform passes must be a callable that resolves to passes"
                    )
                passes = pass_callable(method_name, ep)
                if isinstance(passes, GraphModulePassManager):
                    pass_manager = passes
                    break
                else:
                    transform_passes[method_name].extend(passes)
            if pass_manager:
                break

        # An empty dict is not no passes: EdgeProgramManager deep-copies every
        # method the dict does not name, so it would copy to apply nothing.
        final_passes = pass_manager or _drop_empty(transform_passes) or None

        export_recipe = artifact.context.get("export_recipe")
        lowering_recipe = getattr(export_recipe, "lowering_recipe", None)

        if (
            lowering_recipe is not None
            and lowering_recipe.pre_partitioning_callback is not None
        ):
            lowering_recipe.pre_partitioning_callback(self._partitioners, artifact.data)

        with validation_disabled():
            edge_program_manager = to_edge_transform_and_lower(
                exported_programs,
                partitioner=self._partitioners,
                transform_passes=final_passes,
                constant_methods=constant_methods,
                compile_config=self._compile_config,
                generate_etrecord=generate_etrecord,
            )

        self._artifact = artifact.copy_with_new_data(edge_program_manager)
        _add_delegation_info_context(self._artifact, edge_program_manager)

    @property
    def delegation_info(self) -> Any:
        """
        Returns the delegation info.
        """
        return self._artifact.get_context("delegation_info")

    @property
    def delegation_info_by_method(self) -> Dict[str, Any]:
        """
        Returns the delegation info for every method, keyed by method name.
        """
        return self._artifact.get_context("delegation_info_by_method")


class ExecutorchStage(Stage):
    """
    Convert to ExecutorchProgramManager.
    """

    def __init__(self, backend_config: Any) -> None:
        super().__init__()
        self._backend_config = backend_config

    @property
    def stage_type(self) -> str:
        return StageType.TO_EXECUTORCH

    @property
    def valid_predecessor_stages(self) -> List["StageType"]:
        return [
            StageType.TO_EDGE_TRANSFORM_AND_LOWER,
            StageType.TO_BACKEND,
            StageType.EDGE_PROGRAM_MANAGER_TRANSFORM,  # Added for server model generation (skipping TO_BACKEND)
        ]

    @property
    def can_start_pipeline(self) -> bool:
        return False

    def run(self, artifact: PipelineArtifact) -> None:
        """
        Convert to ExecutorchProgramManager.
        """
        edge_program_manager = artifact.data

        # Process inputs
        if edge_program_manager is None:
            raise RuntimeError("Edge program manager is not set.")

        # Convert to ExecutorchProgramManager
        executorch_program_manager = edge_program_manager.to_executorch(
            self._backend_config
        )
        self._artifact = artifact.copy_with_new_data(executorch_program_manager)


class SourceTransformStage(Stage):
    """
    Apply source transformations and optional AO quantization to the model.

    Each source transform must return the nn.Module to use.
    """

    def __init__(
        self,
        quantization_recipe: Optional[QuantizationRecipe],
        in_place: bool = False,
        source_transform_passes: Optional[
            List[Callable[[nn.Module], nn.Module]]
        ] = None,
    ) -> None:
        super().__init__()
        self._quantization_recipe = quantization_recipe
        self._source_transform_passes = source_transform_passes
        self._in_place = in_place
        self._transformed_models: Dict[str, nn.Module] = {}

    def release_artifact(self) -> None:
        super().release_artifact()
        self._transformed_models = {}

    @property
    def stage_type(self) -> str:
        return StageType.SOURCE_TRANSFORM

    @property
    def valid_predecessor_stages(self) -> List["StageType"]:
        return []

    @property
    def can_start_pipeline(self) -> bool:
        return True

    def _apply_source_transforms(self, models: dict[str, nn.Module]) -> None:
        transformed_by_id: dict[int, nn.Module] = {}
        for method_name, model in list(models.items()):
            original_id = id(model)
            if original_id in transformed_by_id:
                models[method_name] = transformed_by_id[original_id]
                continue
            for transform in self._source_transform_passes or []:
                if not callable(transform):
                    raise TypeError("Source transform passes must be callable")
                model = transform(model)
                if not isinstance(model, nn.Module):
                    raise TypeError(
                        f"Source transform {transform!r} must return an nn.Module, "
                        f"got {type(model).__name__}"
                    )
            transformed_by_id[original_id] = model
            models[method_name] = model

    def run(self, artifact: PipelineArtifact) -> None:
        """
        Apply source transformations to the model.
        """
        ao_configs = (
            self._quantization_recipe.ao_quantization_configs
            if self._quantization_recipe
            else None
        )
        if not ao_configs and not self._source_transform_passes:
            logging.info(
                "No source transform passes and no AO quantization configs for SourceTransformStage, returning original artifact"
            )
            self._artifact = artifact
            return

        assert isinstance(artifact.data, dict)

        method_configs = {}
        for name in artifact.data:
            selected = [
                config
                for config in ao_configs or ()
                if (
                    self._quantization_recipe.method_names is None
                    or name in self._quantization_recipe.method_names
                )
                and (config.method_names is None or name in config.method_names)
            ]
            method_configs[name] = selected

        if any(len(selected) > 1 for selected in method_configs.values()):
            raise ValueError(
                "AO quantization configs cannot be reliably composed together, multiple quantization configs for one method are disallowed"
            )

        # A second copy of the model is not affordable for every caller, so
        # large models can opt out and have their own model mutated instead.
        copy_by_scope = not self._in_place and not self._source_transform_passes
        models = (
            dict(artifact.data)
            if copy_by_scope
            else artifact.data if self._in_place else copy.deepcopy(artifact.data)
        )

        self._apply_source_transforms(models)

        # Different method scopes can share entire models or individual layers.
        # Copy each distinct configuration group before mutating any of them.
        groups = defaultdict(dict)
        for name, model in models.items():
            configs = method_configs[name]
            groups[id(configs[0]) if configs else None][name] = model
        for key, group in groups.items():
            if copy_by_scope or (key is not None and len(groups) > 1):
                # This also duplicates untouched weights shared across groups.
                group = copy.deepcopy(group)
            if key is None:
                models.update(group)
                continue
            seen = set()
            for name, model in group.items():
                if id(model) not in seen:
                    config = method_configs[name][0]
                    quantize_(model, config.ao_base_config, config.filter_fn)
                    unwrap_tensor_subclass(model)
                    seen.add(id(model))
                models[name] = model

        self._transformed_models = models
        self._artifact = artifact.copy_with_new_data(models)


class QuantizeStage(Stage):
    """
    Optional stage: Perform post-training quantization on the model.
    """

    def __init__(
        self,
        quantization_recipe: Optional[QuantizationRecipe],
        pre_trace_hooks: Optional[List[Callable[[str, nn.Module], None]]] = None,
        strict: bool = True,
    ) -> None:
        super().__init__()
        self.strict = strict
        self._quantization_recipe = quantization_recipe
        self._pre_trace_hooks = pre_trace_hooks

    @property
    def stage_type(self) -> str:
        return StageType.QUANTIZE

    @property
    def valid_predecessor_stages(self) -> List["StageType"]:
        return [StageType.SOURCE_TRANSFORM]

    @property
    def can_start_pipeline(self) -> bool:
        return True

    def _get_quantizer_for_prepare_pt2e(self, quantizers: List[Any]):
        torch_ao_quantizers = []
        torchao_pt2e_quantizers = []

        for quantizer in quantizers:
            if isinstance(quantizer, TorchAOPT2EQuantizer):
                torchao_pt2e_quantizers.append(quantizer)
            else:
                # torch.ao quantizer support will soon be deprecated, remove this once CoreML moves to torchao quantizer
                logging.warning(
                    f"torch.ao quantizer {quantizer} is deprecated, consider moving to torchao quantizer"
                )
                torch_ao_quantizers.append(quantizer)

        if torch_ao_quantizers and torchao_pt2e_quantizers:
            raise ValueError("Mixed quantizer types are not supported")
        if len(torch_ao_quantizers) > 1:
            raise ValueError(
                "Multiple quantizers of torch.ao.quantization.quantizer not supported"
            )

        if torch_ao_quantizers:
            # prepare_pt2e has backward compat with torch.ao quantizer
            return torch_ao_quantizers[0]
        elif torchao_pt2e_quantizers:
            # Multiple torchao quantizers - use ComposableQuantizer
            return ComposableQuantizer(torchao_pt2e_quantizers)
        else:
            raise ValueError("No quantizers detected")

    @staticmethod
    def _apply_passes(
        model: "torch.fx.GraphModule",
        passes: Optional[List[Callable]],
    ) -> "torch.fx.GraphModule":
        for pass_fn in passes or []:
            try:
                model = pass_fn(model)
            except Exception as exc:
                raise RuntimeError(
                    f"QuantizeStage: Pass '{pass_fn!r}' raised an error: {exc}"
                ) from exc
        return model

    @staticmethod
    def _calibrate(
        prepared_model: torch.fx.GraphModule,
        method_name: str,
        calibration_inputs: Iterable[tuple],
    ) -> None:
        calibrated = False
        for inputs in calibration_inputs:
            prepared_model(*inputs)
            calibrated = True
        if not calibrated:
            raise ValueError(f"Empty calibration inputs for method {method_name!r}")

    def run(self, artifact: PipelineArtifact) -> None:
        if not self._quantization_recipe or not self._quantization_recipe.quantizers:
            logging.info(
                "Quantization recipe is invalid to run QuantizeStage, returning original model"
            )
            self._artifact = artifact
            return

        assert isinstance(artifact.data, dict)

        recipe = self._quantization_recipe
        models = artifact.data
        example_inputs = artifact.get_context("example_inputs")

        quantized_models = {}

        for method_name, model in models.items():
            if (
                recipe.method_names is not None
                and method_name not in recipe.method_names
            ):
                quantized_models[method_name] = model
                continue
            if method_name not in example_inputs or not example_inputs[method_name]:
                raise ValueError(
                    f"Example inputs for method {method_name} not found or empty."
                )

            inputs = example_inputs[method_name][0]

            # When dynamic_batch_size is requested, mark dimension 0 of every
            # tensor input as dynamic so that a QAT training loop can feed
            # mini-batches of arbitrary size through the prepared graph.
            export_dynamic_shapes = artifact.get_context("dynamic_shapes", {}).get(
                method_name
            )
            if recipe.dynamic_batch_size:
                from torch.export import Dim

                batch = Dim("batch", min=1)
                export_dynamic_shapes = tuple(
                    {0: batch} if isinstance(t, torch.Tensor) else None for t in inputs
                )

            # For PTQ always export in eval mode.
            # For QAT the default is train mode so that batch_norm and dropout decompose with training-mode
            # semantics at capture time, or optionally the model can be exported in eval mode.
            if recipe.is_qat and not recipe.qat_export_in_eval_mode:
                model.train()
            else:
                model.eval()

            with torch.no_grad():
                _apply_pre_trace_hooks(self._pre_trace_hooks, method_name, model)

            program = torch.export.export(
                model, inputs, dynamic_shapes=export_dynamic_shapes, strict=self.strict
            )
            if recipe.preserve_ops is not None:
                decomp_table = torch.export.default_decompositions()
                remove_decompositions(decomp_table, recipe.preserve_ops)
                program = program.run_decompositions(decomp_table)
            captured_graph = program.module()

            # Pass 1: pre-prepare passes.
            captured_graph = self._apply_passes(
                captured_graph, recipe.pre_prepare_passes
            )

            quantizer = self._get_quantizer_for_prepare_pt2e(recipe.quantizers)

            if recipe.quantizer_transform is not None:
                quantizer = recipe.quantizer_transform(method_name, quantizer)

            if recipe.is_qat:
                if recipe.train_fn is None:
                    raise ValueError("train_fn must be provided when is_qat=True")
                prepared_model = prepare_qat_pt2e(captured_graph, quantizer)

                # Pass 2: post-prepare passes.
                prepared_model = self._apply_passes(
                    prepared_model, recipe.post_prepare_passes
                )

                allow_exported_model_train_eval(prepared_model)
                move_exported_model_to_train(prepared_model)
                recipe.train_fn(prepared_model)
                move_exported_model_to_eval(prepared_model)
            else:
                prepared_model = prepare_pt2e(captured_graph, quantizer)

                # Pass 2: post-prepare passes.
                prepared_model = self._apply_passes(
                    prepared_model, recipe.post_prepare_passes
                )

                factory = recipe.calibration_factory_for(method_name)
                self._calibrate(
                    prepared_model,
                    method_name,
                    factory() if factory is not None else example_inputs[method_name],
                )

            # Pass 3: pre-convert passes.
            prepared_model = self._apply_passes(
                prepared_model, recipe.pre_convert_passes
            )

            quantized_model = convert_pt2e(prepared_model, **recipe.convert_kwargs)

            # Pass 4: post-convert passes.
            quantized_model = self._apply_passes(
                quantized_model, recipe.post_convert_passes
            )

            quantized_models[method_name] = quantized_model

        self._artifact = artifact.copy_with_new_data(quantized_models)
        self._artifact.add_context(
            "pre_trace_hooks_applied",
            (
                (recipe.method_names if recipe.method_names is not None else True)
                if self._pre_trace_hooks
                else False
            ),
        )


class ToEdgeStage(Stage):
    """
    Stage: Convert ExportedProgram to EdgeProgramManager.
    """

    def __init__(
        self,
        edge_compile_config: Optional[EdgeCompileConfig] = None,  # pyre-ignore
    ) -> None:
        super().__init__()
        self._edge_compile_config = edge_compile_config

    @classmethod
    def from_recipe(cls, lowering_recipe: Optional["LoweringRecipe"]) -> "ToEdgeStage":
        if lowering_recipe is None:
            return cls()

        return cls(
            edge_compile_config=lowering_recipe.edge_compile_config,
        )

    @property
    def stage_type(self) -> str:
        return StageType.TO_EDGE

    @property
    def valid_predecessor_stages(self) -> List["StageType"]:
        return [StageType.TORCH_EXPORT]

    @property
    def can_start_pipeline(self) -> bool:
        return True

    def run(self, artifact: PipelineArtifact) -> None:
        """
        Convert ExportedProgram to EdgeProgramManager.

        Args:
            artifact: Contains exported programs and context
        """
        exported_programs = artifact.data
        constant_methods = artifact.get_context("constant_methods")

        # Convert to edge program manager
        edge_program_manager = to_edge(
            exported_programs,
            constant_methods=constant_methods,
            compile_config=self._edge_compile_config,
            generate_etrecord=artifact.get_context("generate_etrecord", False),
        )

        self._artifact = artifact.copy_with_new_data(edge_program_manager)


class EdgeProgramManagerTransformStage(Stage):
    """
    Stage: Apply transformation passes that require EdgeProgramManager.

    This stage enables dynamic pass generation where passes need access to the
    EdgeProgramManager instance. Passes are applied sequentially, allowing
    to control order and dependencies between pass groups.
    """

    def __init__(
        self,
        edge_transform_passes: (
            None
            | List[
                Callable[
                    [str, ExportedProgram], List[PassType] | GraphModulePassManager
                ]
            ]
        ) = None,
        edge_manager_transform_passes: (
            None
            | List[
                Callable[[EdgeProgramManager], List[PassType] | GraphModulePassManager]
            ]
        ) = None,
    ) -> None:
        """
        Initialize the EdgeProgramManagerTransformStage.

        Args:
            edge_manager_transform_passes: List of callables that take EdgeProgramManager
                                           and return either List[PassType] or PassManager.
                                           Each callable is applied sequentially, allowing
                                           backends to control pass ordering and dependencies.
        """
        super().__init__()
        self._edge_transform_passes = edge_transform_passes or []
        self._edge_manager_transform_passes = edge_manager_transform_passes or []

    @classmethod
    def from_recipe(
        cls, lowering_recipe: Optional[LoweringRecipe]
    ) -> "EdgeProgramManagerTransformStage":
        if lowering_recipe is None:
            return cls()

        return cls(
            edge_transform_passes=lowering_recipe.edge_transform_passes,
            edge_manager_transform_passes=lowering_recipe.edge_manager_transform_passes,
        )

    @property
    def stage_type(self) -> str:
        return StageType.EDGE_PROGRAM_MANAGER_TRANSFORM

    @property
    def valid_predecessor_stages(self) -> List["StageType"]:
        return [
            StageType.TO_EDGE,
            StageType.TO_EDGE_TRANSFORM_AND_LOWER,
        ]

    @property
    def can_start_pipeline(self) -> bool:
        return False

    def run(self, artifact: PipelineArtifact) -> None:
        """
        Apply transformation passes sequentially.

        Args:
            artifact: Pipeline artifact containing EdgeProgramManager
        """
        edge_program_manager = artifact.data

        if not isinstance(edge_program_manager, EdgeProgramManager):
            raise TypeError(
                f"Expected EdgeProgramManager but got {type(edge_program_manager)}"
            )

        if not self._edge_transform_passes and not self._edge_manager_transform_passes:
            self._artifact = artifact
            return

        # Detect if any callable returns PassManager
        pass_manager = None
        transform_passes = defaultdict(list)
        for method_name in edge_program_manager.methods:
            # Resolve transform passes if it's a callable
            ep = edge_program_manager.exported_program(method_name)
            for pass_callable in self._edge_transform_passes or []:
                if not callable(pass_callable):
                    raise ValueError(
                        "Transform passes must be a callable that resolves to passes"
                    )
                passes = pass_callable(method_name, ep)
                if isinstance(passes, GraphModulePassManager):
                    pass_manager = passes
                    break
                else:
                    transform_passes[method_name].extend(passes)
            if pass_manager:
                break

        # See EdgeTransformAndLowerStage.run.
        final_passes = pass_manager or _drop_empty(transform_passes) or None
        if final_passes is not None:
            edge_program_manager = edge_program_manager.transform(final_passes)

        # Run edge manager transform passes
        for pass_callable in self._edge_manager_transform_passes:
            passes = pass_callable(edge_program_manager)
            if passes:
                edge_program_manager = edge_program_manager.transform(passes)

        self._artifact = artifact.copy_with_new_data(edge_program_manager)


class ToBackendStage(Stage):
    """
    Stage: Apply partitioning to EdgeProgramManager.
    """

    def __init__(
        self,
        partitioners: Optional[Union[List[Any], Dict[str, List[Any]]]] = None,
    ) -> None:
        super().__init__()
        self._partitioners = partitioners

    @classmethod
    def from_recipe(
        cls, lowering_recipe: Optional["LoweringRecipe"]
    ) -> "ToBackendStage":
        if lowering_recipe is None:
            return cls()

        return cls(
            partitioners=lowering_recipe.partitioners,
        )

    @property
    def stage_type(self) -> str:
        return StageType.TO_BACKEND

    @property
    def valid_predecessor_stages(self) -> List["StageType"]:
        return [
            StageType.TO_EDGE,
            StageType.EDGE_PROGRAM_MANAGER_TRANSFORM,
        ]

    @property
    def can_start_pipeline(self) -> bool:
        return False

    def run(self, artifact: PipelineArtifact) -> None:
        """
        Apply partitioning to EdgeProgramManager.

        Args:
            artifact: Contains edge program manager and context
        """
        edge_program_manager = artifact.data

        if edge_program_manager is None:
            raise RuntimeError("Edge program manager is not set.")

        # Apply partitioners if available
        if self._partitioners is not None and len(self._partitioners) > 0:
            with validation_disabled():
                if isinstance(self._partitioners, dict):
                    method_names = list(self._partitioners)
                    for partitioner_round in zip_longest(*self._partitioners.values()):
                        partitioners_by_method = {
                            method_name: partitioner
                            for method_name, partitioner in zip(
                                method_names, partitioner_round
                            )
                            if partitioner is not None
                        }
                        edge_program_manager = edge_program_manager.to_backend(
                            partitioners_by_method
                        )
                else:
                    # pyre-ignore
                    for partitioner in self._partitioners:
                        edge_program_manager = edge_program_manager.to_backend(
                            partitioner
                        )

        self._artifact = artifact.copy_with_new_data(edge_program_manager)
        _add_delegation_info_context(self._artifact, edge_program_manager)

    @property
    def delegation_info(self) -> Any:
        """
        Returns the delegation info.
        """
        return self._artifact.get_context("delegation_info")

    @property
    def delegation_info_by_method(self) -> Dict[str, Any]:
        """
        Returns the delegation info for every method, keyed by method name.
        """
        return self._artifact.get_context("delegation_info_by_method")
