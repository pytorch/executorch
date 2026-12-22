# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025 Arm Limited and/or its affiliates.
# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
import dataclasses
import logging
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, EnumMeta
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

import torch
from executorch.exir import EdgeProgramManager, ExportedProgram

from executorch.exir._warnings import experimental

from executorch.exir.backend.partitioner import Partitioner
from executorch.exir.capture import EdgeCompileConfig, ExecutorchBackendConfig
from executorch.exir.pass_manager import PassManager, PassType
from torchao.core.config import AOBaseConfig
from torchao.quantization.pt2e.quantizer import Quantizer

from .types import StageType


"""
Export recipe definitions for ExecuTorch.

This module provides the data structures needed to configure the export process
for ExecuTorch models, including export configurations and quantization recipes.
"""


# Operator lists say which ops to keep, not in what order.
_UNORDERED_EDGE_CONFIG_FIELDS = ("preserve_ops", "_core_aten_ops_exception_list")


def _edge_config_key(config: EdgeCompileConfig) -> tuple:
    return tuple(
        (
            frozenset(getattr(config, f.name) or [])
            if f.name in _UNORDERED_EDGE_CONFIG_FIELDS
            else getattr(config, f.name)
        )
        for f in dataclasses.fields(config)
    )


def _edge_compile_configs_agree(
    left: EdgeCompileConfig, right: EdgeCompileConfig
) -> bool:
    return left is right or _edge_config_key(left) == _edge_config_key(right)


def _edge_compile_config_conflict(configs: List[tuple[str, EdgeCompileConfig]]) -> str:
    """Report only the fields the configs actually disagree on."""

    def render(config: EdgeCompileConfig, name: str) -> str:
        value = getattr(config, name)
        if name in _UNORDERED_EDGE_CONFIG_FIELDS:
            return str(sorted(str(op) for op in value or []))
        return str(value)

    keys = [_edge_config_key(config) for _, config in configs]
    return "; ".join(
        f"{field.name} ("
        + ", ".join(f"{name}={render(config, field.name)}" for name, config in configs)
        + ")"
        for i, field in enumerate(dataclasses.fields(configs[0][1]))
        if any(key[i] != keys[0][i] for key in keys[1:])
    )


class RecipeTypeMeta(EnumMeta, ABCMeta):
    """Metaclass that combines EnumMeta and ABCMeta"""

    pass


class RecipeType(Enum, metaclass=RecipeTypeMeta):
    """
    Base recipe type class that backends can extend to define their own recipe types.
    Backends should create their own enum classes that inherit from RecipeType:
    """

    @classmethod
    @abstractmethod
    def get_backend_name(cls) -> str:
        """
        Return the backend name for this recipe type.

        Returns:
            str: The backend name (e.g., "xnnpack", "qnn", etc.)
        """
        pass


class Mode(str, Enum):
    """
    Export mode enumeration.

    Attributes:
        DEBUG: Debug mode with additional checks and information
        RELEASE: Release mode optimized for performance
    """

    DEBUG = "debug"
    RELEASE = "release"


@dataclass
class AOQuantizationConfig:
    """
    Configuration for torchao quantization with optional filter function.

    Attributes:
        ao_base_config: The AOBaseConfig for quantization
        filter_fn: Optional filter function to selectively apply quantization
    """

    ao_base_config: AOBaseConfig
    filter_fn: Optional[Callable[[torch.nn.Module, str], bool]] = None
    method_names: frozenset[str] | None = None


@dataclass
class QuantizationRecipe:
    """
    Configuration recipe for quantization.

    This class holds the configuration parameters for quantizing a model, supporting
    both post-training quantization (PTQ) and quantization-aware training (QAT).

    Attributes:
        quantizers: Optional list of quantizers for model quantization.
        ao_quantization_configs: Optional list of AOQuantizationConfig objects that pair
                                 AOBaseConfig with optional filter functions.
        is_qat: If True, use the QAT flow (prepare_qat_pt2e -> train_fn -> convert_pt2e).
                If False (default), use the PTQ flow (prepare_pt2e -> calibrate -> convert_pt2e).
        dynamic_batch_size: If True, dimension 0 (batch) of the calibration/QAT
                            training inputs may vary. Otherwise it is fixed to the
                            example inputs' batch size.
        method_names: Restrict quantization to these named entry points.
        calibration_inputs_by_method: Representative inputs for individual methods,
            overriding calibration_inputs_fn for those methods.
        requires_calibration: Whether the PT2E quantizers need representative activation
            statistics. Dynamic-only recipes can set this to False.
        quantizer_transform: Optionally adapt the composed quantizer to each method.
        calibration_inputs_fn: Optional callable returning an iterable of input tuples used for
                               PTQ calibration. When None (default), the example inputs are used.
                               Ignored when is_qat=True.
        train_fn: Callable that receives the prepared GraphModule and trains it.
                  Required when is_qat=True; ignored otherwise.
        pre_prepare_passes: Optional list of callables applied to the captured GraphModule
                            before prepare_pt2e / prepare_qat_pt2e.
                            Each callable receives a GraphModule and must return a GraphModule.
        post_prepare_passes: Optional list of callables applied to the prepared GraphModule
                             after prepare_pt2e / prepare_qat_pt2e and before calibration / training.
                             Each callable receives a GraphModule and must return a GraphModule.
        pre_convert_passes: Optional list of callables applied to the GraphModule after
                            calibration (PTQ) or training (QAT) and before convert_pt2e.
                            Each callable receives a GraphModule and must return a GraphModule.
        post_convert_passes: Optional list of callables applied to the GraphModule after convert_pt2e.
                             Each callable receives a GraphModule and must return a GraphModule.
        preserve_ops: When set, the program captured for quantization is decomposed to
                      core ATen, keeping these ops whole, before pre_prepare_passes and
                      prepare_pt2e / prepare_qat_pt2e see it. Use it when the quantizer
                      matches core ATen ops. When None (default), the capture is not
                      decomposed.
        convert_kwargs: Keyword arguments forwarded to convert_pt2e on the quantizers
                        (PT2E) path. Empty by default, using TorchAO's conversion
                        defaults. Combined recipes merge these arguments and must
                        agree on any shared keys. A supplied argument applies to
                        all quantizers and methods in the combined recipe; an
                        omitted key does not constrain its value. Recipes that
                        need to restore mutable buffers after calibration can use
                        pre_convert_passes before folding their storage.
        qat_export_in_eval_mode: When True and is_qat=True, the model is put into eval mode before
                             torch.export.export(). The train_fn is then responsible for calling
                             model.train() internally after prepare_qat_pt2e. This follows the
                             torchao-recommended QAT workflow. When False (default) and is_qat=True,
                             the model is put into train mode before export so that batch_norm and
                             dropout decompose with training-mode semantics at capture time.
                             Ignored for PTQ (always eval).
    """

    quantizers: Optional[List[Quantizer]] = None
    ao_quantization_configs: Optional[List[AOQuantizationConfig]] = None
    is_qat: bool = False
    dynamic_batch_size: bool = False
    calibration_inputs_fn: Optional[Callable[[], Iterable[tuple]]] = None
    train_fn: Optional[Callable[["torch.fx.GraphModule"], None]] = None
    qat_export_in_eval_mode: bool = False
    pre_prepare_passes: Optional[
        List[Callable[["torch.fx.GraphModule"], "torch.fx.GraphModule"]]
    ] = None
    post_prepare_passes: Optional[
        List[Callable[["torch.fx.GraphModule"], "torch.fx.GraphModule"]]
    ] = None
    pre_convert_passes: Optional[
        List[Callable[["torch.fx.GraphModule"], "torch.fx.GraphModule"]]
    ] = None
    post_convert_passes: Optional[
        List[Callable[["torch.fx.GraphModule"], "torch.fx.GraphModule"]]
    ] = None
    preserve_ops: Optional[List[torch._ops.OpOverload]] = None
    convert_kwargs: Dict[str, Any] = field(default_factory=dict)

    method_names: frozenset[str] | None = None
    calibration_inputs_by_method: dict[str, Callable[[], Iterable[tuple]]] | None = None
    requires_calibration: bool = True
    # Adapt the composed backend quantizer to a particular method before prepare.
    quantizer_transform: Callable[[str, Quantizer], Quantizer] | None = None

    def calibration_factory_for(
        self, method_name: str
    ) -> Callable[[], Iterable[tuple]] | None:
        """Return the method override, the default factory, or None to use example inputs."""
        return (self.calibration_inputs_by_method or {}).get(
            method_name, self.calibration_inputs_fn
        )

    def get_quantizers(self) -> Optional[List[Quantizer]]:
        """
        Get the quantizers associated with this recipe.

        Returns:
            The quantizers if any are set, otherwise None
        """
        return self.quantizers


@dataclass
class LoweringRecipe:
    """
    Configuration recipe for lowering and partitioning.

    This class holds the configuration parameters for lowering a model
    to backend-specific representations.

    Attributes:
        partitioners: Optional partitioners for model partitioning. Either a list
                      applied to every method, or a dict mapping method names to
                      per-method partitioner lists. Use the dict form when
                      backends need per-method compile specs.
        edge_transform_passes: Optional list of callables that take (method_name: str, exported_program: ExportedProgram)
                               and return either List[PassType] or PassManager to be applied during edge lowering.
        edge_manager_transform_passes: Optional list of callables that take EdgeProgramManager as argument
                                        and return passes to be applied. Applied sequentially after TO_EDGE stage.
        edge_compile_config: Optional edge compilation configuration
        pre_partitioning_callback: Optional callable invoked just before partitioning with
                                   `(partitioners, programs)` arguments.
    """

    partitioners: Optional[Union[List[Partitioner], Dict[str, List[Partitioner]]]] = (
        None
    )
    edge_transform_passes: (
        None | List[Callable[[str, ExportedProgram], List[PassType] | PassManager]]
    ) = None
    # pyre-ignore[11]: Type not defined
    edge_manager_transform_passes: (
        None | List[Callable[[EdgeProgramManager], List[PassType] | PassManager]]
    ) = None
    # pyre-ignore[11]: Type not defined
    edge_compile_config: Optional[EdgeCompileConfig] = None
    pre_partitioning_callback: Optional[
        Callable[[Optional[list[Partitioner]], dict[str, ExportedProgram]], None]
    ] = None


@dataclass
class _CombineAccumulator:
    """Private accumulator used by ExportRecipe._collect_recipe_fields."""

    partitioners: list = field(default_factory=list)
    partitioners_by_method: dict = field(default_factory=dict)
    quantizers: list = field(default_factory=list)
    ao_quantization_configs: list = field(default_factory=list)
    pre_edge_passes: list = field(default_factory=list)
    source_transform_passes: list = field(default_factory=list)
    pre_trace_hooks: list = field(default_factory=list)
    edge_transform_passes: list = field(default_factory=list)
    edge_manager_transform_passes: list = field(default_factory=list)
    pre_prepare_passes: list = field(default_factory=list)
    post_prepare_passes: list = field(default_factory=list)
    pre_convert_passes: list = field(default_factory=list)
    post_convert_passes: list = field(default_factory=list)
    is_qat_values: list = field(default_factory=list)
    dynamic_batch_size_values: list = field(default_factory=list)
    train_fn_values: list = field(default_factory=list)
    qat_export_in_eval_mode_values: list = field(default_factory=list)
    convert_kwargs: dict = field(default_factory=dict)
    calibration_inputs_fn_values: list = field(default_factory=list)
    preserve_ops_values: list = field(default_factory=list)
    strict_values: list = field(default_factory=list)
    mode_values: list = field(default_factory=list)
    pipeline_stages_values: list = field(default_factory=list)
    source_transform_in_place_values: list = field(default_factory=list)
    release_intermediate_artifacts_values: list = field(default_factory=list)
    generate_etrecord_values: list = field(default_factory=list)
    backend_config: object = None
    pre_partitioning_callbacks: list = field(default_factory=list)


@experimental(
    "This API and all of its related functionality such as ExportSession and ExportRecipe are experimental."
)
@dataclass
class ExportRecipe:
    """
    Configuration recipe for the export process.

    This class holds the configuration parameters for exporting a model,
    including compilation and transformation options.

    Attributes:
        name: Optional name for the recipe
        quantization_recipe: Optional quantization recipe for model quantization
        aten_transform_passes: Optional list of functions to apply transformation passes to the program before edge lowering.
                               These callables are invoked to modify and return the transformed program.
        source_transform_passes: Optional list of nn.Module transforms applied once
                               during the SOURCE_TRANSFORM stage, before quantization.
                               Each is applied once per distinct model object, so a
                               model shared by several methods is transformed once.
                               Each pass must return the nn.Module to use, even when
                               it mutates its input in place.
        pre_trace_hooks: Optional list of (method_name, model) callables invoked
                               before each method's first trace: in QUANTIZE for PT2E,
                               otherwise in TORCH_EXPORT.
                               Hooks may only change Python configuration, such as
                               kernel selection, never tensor state or module structure.
                               Tensor storage remains shared. Configuration persists
                               on shared models, so hooks must overwrite the settings
                               they own for each method. Return values are ignored.
                               Hooks are not repeated on converted PT2E graphs.
        source_transform_in_place: Skip the defensive deepcopy in the SOURCE_TRANSFORM
                               stage and mutate the caller's model. Necessary for models
                               large enough that a second copy will not fit in memory.
        release_intermediate_artifacts: Drop each stage's output once the next stage
                               has consumed it, so only the final artifact stays
                               resident. Necessary for models whose intermediates do
                               not all fit in memory at once. Makes
                               get_exported_program(), get_edge_program_manager(),
                               and print_delegation_info() unavailable after export.
        lowering_recipe: Optional lowering recipe for model lowering and partitioning
        executorch_backend_config: Optional backend configuration for ExecuTorch
        pipeline_stages: Optional list of stages to execute, defaults to a standard pipeline.
        mode: Export mode (debug or release)
        strict: Set the strict flag in the torch export call.
        generate_etrecord: When True, the export pipeline captures an ETRecord for
                           use with the ExecuTorch devtools (profiling, debugging).
    """

    name: Optional[str] = None
    quantization_recipe: Optional[QuantizationRecipe] = None
    aten_transform_passes: Optional[
        List[Callable[[str, ExportedProgram], ExportedProgram]]
    ] = None
    source_transform_in_place: bool = False
    lowering_recipe: Optional[LoweringRecipe] = None
    # pyre-ignore[11]: Type not defined
    executorch_backend_config: Optional[ExecutorchBackendConfig] = None
    pipeline_stages: Optional[List[StageType]] = None
    mode: Mode = Mode.RELEASE
    strict: bool = True
    source_transform_passes: Optional[
        List[Callable[[torch.nn.Module], torch.nn.Module]]
    ] = None
    pre_trace_hooks: Optional[List[Callable[[str, torch.nn.Module], None]]] = None
    release_intermediate_artifacts: bool = False
    generate_etrecord: bool = False

    @classmethod
    def get_recipe(cls, recipe: "RecipeType", **kwargs) -> "ExportRecipe":
        """
        Get an export recipe from backend. Backend is automatically determined based on the
        passed recipe type.

        Args:
            recipe: The type of recipe to create
            **kwargs: Recipe-specific parameters

        Returns:
            ExportRecipe configured for the specified recipe type
        """
        from .recipe_registry import recipe_registry

        if not isinstance(recipe, RecipeType):
            raise ValueError(f"Invalid recipe type: {recipe}")

        backend = recipe.get_backend_name()
        export_recipe = recipe_registry.create_recipe(recipe, backend, **kwargs)
        if export_recipe is None:
            supported = recipe_registry.get_supported_recipes(backend)
            raise ValueError(
                f"Recipe '{recipe.value}' not supported by '{backend}'. "
                f"Supported: {[r.value for r in supported]}"
            )
        return export_recipe

    @classmethod
    def combine(
        cls, recipes: List["ExportRecipe"], recipe_name: Optional[str] = None
    ) -> "ExportRecipe":
        """
        Combine multiple ExportRecipe objects into a single recipe.

        Args:
            recipes: List of ExportRecipe objects to combine
            recipe_name: Optional name for the combined recipe

        Returns:
            A new ExportRecipe that combines all input recipes

        Example:
            recipe1 = ExportRecipe.get_recipe(CoreMLRecipeType.FP32)
            recipe2 = ExportRecipe.get_recipe(XNNPackRecipeType.FP32)
            combined_recipe = ExportRecipe.combine(
                [recipe1, recipe2],
                recipe_name="multi_backend_coreml_xnnpack_fp32"
            )
        """
        if not recipes:
            raise ValueError("Recipes cannot be empty")

        if len(recipes) == 1:
            return recipes[0]

        return cls._combine_recipes(recipes, recipe_name)

    @staticmethod
    def _assert_scalar_fields_agree(field_name: str, values: list) -> None:
        """Raise ValueError when a scalar field has conflicting values across recipes."""
        unique = set(values)
        if len(unique) > 1:
            raise ValueError(
                f"Cannot combine recipes with conflicting '{field_name}' values: {unique}"
            )

    @classmethod
    def _combine_quantization_recipe(
        cls,
        is_qat_values: list,
        dynamic_batch_size_values: list,
        train_fn_values: list,
        calibration_inputs_fn_values: list,
        preserve_ops_values: list,
        all_quantizers: list,
        all_ao_quantization_configs: list,
        all_pre_prepare_passes: list,
        all_post_prepare_passes: list,
        all_pre_convert_passes: list,
        all_post_convert_passes: list,
        qat_export_in_eval_mode_values: list,
        convert_kwargs: dict,
    ) -> "Optional[QuantizationRecipe]":
        """
        Build the combined QuantizationRecipe from the collected quantization fields.

        Returns None when no recipe contributed any quantization fields, and logs
        an INFO message so callers know quantization is absent from the combination.
        """
        # is_qat must agree: the two flows (QAT vs PTQ) are incompatible.
        cls._assert_scalar_fields_agree("is_qat", is_qat_values)
        cls._assert_scalar_fields_agree(
            "qat_export_in_eval_mode", qat_export_in_eval_mode_values
        )

        # At most one recipe may supply a train_fn.
        non_none_train_fns = [f for f in train_fn_values if f is not None]
        if len(non_none_train_fns) > 1:
            raise ValueError(
                "Cannot combine recipes: more than one recipe provides a train_fn."
            )

        # The capture is decomposed if any recipe asks for it, keeping every op any
        # of them keeps.
        preserve_ops_lists = [ops for ops in preserve_ops_values if ops is not None]
        combined_preserve_ops = (
            list(dict.fromkeys(op for ops in preserve_ops_lists for op in ops))
            if preserve_ops_lists
            else None
        )

        # Multiple calibration_inputs_fn values are chained into a single factory.
        non_none_calib_fns = [f for f in calibration_inputs_fn_values if f is not None]
        if len(non_none_calib_fns) > 1:
            _fns = non_none_calib_fns

            def _combined_calib_fn():
                for _fn in _fns:
                    yield from _fn()

            combined_calib_fn: "Optional[Callable[[], Iterable[tuple]]]" = (
                _combined_calib_fn
            )
        else:
            combined_calib_fn = non_none_calib_fns[0] if non_none_calib_fns else None

        if not (
            all_quantizers
            or all_ao_quantization_configs
            or all_pre_prepare_passes
            or all_post_prepare_passes
            or all_pre_convert_passes
            or all_post_convert_passes
            or convert_kwargs
        ):
            logging.info(
                "Combined recipe has no quantizers, quantization configs, "
                "passes, or conversion arguments; quantization_recipe will be None."
            )
            return None

        return QuantizationRecipe(
            quantizers=all_quantizers or None,
            ao_quantization_configs=all_ao_quantization_configs or None,
            is_qat=is_qat_values[0] if is_qat_values else False,
            dynamic_batch_size=any(dynamic_batch_size_values),
            train_fn=non_none_train_fns[0] if non_none_train_fns else None,
            calibration_inputs_fn=combined_calib_fn,
            pre_prepare_passes=all_pre_prepare_passes or None,
            post_prepare_passes=all_post_prepare_passes or None,
            pre_convert_passes=all_pre_convert_passes or None,
            post_convert_passes=all_post_convert_passes or None,
            preserve_ops=combined_preserve_ops,
            convert_kwargs=convert_kwargs,
            qat_export_in_eval_mode=(
                qat_export_in_eval_mode_values[0]
                if qat_export_in_eval_mode_values
                else False
            ),
        )

    @classmethod
    def _combine_lowering_recipe(
        cls,
        backend_recipes: "List[ExportRecipe]",
        all_partitioners: list,
        all_partitioners_by_method: dict,
        all_edge_transform_passes: list,
        all_edge_manager_transform_passes: list,
        all_pre_partitioning_callbacks: list,
    ) -> "Optional[LoweringRecipe]":
        """
        Build the combined LoweringRecipe from per-recipe collected lists.

        Returns None when no recipe contributed any lowering fields, and logs
        an INFO message so callers know lowering is absent from the combination.
        """

        if all_partitioners and all_partitioners_by_method:
            raise ValueError(
                "Cannot combine recipes that mix list-valued and dict-valued "
                "partitioners; convert the list-valued recipe to per-method form."
            )
        combined_partitioners = all_partitioners_by_method or all_partitioners

        # Compare edge_compile_confgs by value, not identity: every provider builds a fresh config object,
        # so asking for the same thing twice is not a conflict.
        distinct: List[tuple[str, EdgeCompileConfig]] = []
        for i, recipe in enumerate(backend_recipes):
            config = (
                recipe.lowering_recipe.edge_compile_config
                if recipe.lowering_recipe
                else None
            )
            if config is None or any(
                _edge_compile_configs_agree(config, seen) for _, seen in distinct
            ):
                continue
            distinct.append((recipe.name or f"recipes[{i}]", config))

        if len(distinct) > 1:
            raise ValueError(
                "Cannot combine recipes whose edge_compile_configs disagree on "
                + _edge_compile_config_conflict(distinct)
            )
        edge_compile_config = copy.deepcopy(distinct[0][1]) if distinct else None

        combined_pre_partitioning_callback = None
        if all_pre_partitioning_callbacks:
            _cbs = all_pre_partitioning_callbacks

            def _chained_pre_partitioning_callback(partitioners, programs):
                for cb in _cbs:
                    try:
                        cb(partitioners, programs)
                    except Exception as e:
                        name = getattr(cb, "__qualname__", repr(cb))
                        raise RuntimeError(
                            f"Pre-partitioning callback `{name}` failed: {e}"
                        ) from e

            combined_pre_partitioning_callback = _chained_pre_partitioning_callback

        if not (
            combined_partitioners
            or all_edge_transform_passes
            or all_edge_manager_transform_passes
            or edge_compile_config
            or combined_pre_partitioning_callback
        ):
            logging.info(
                "Combined recipe has no lowering fields; lowering_recipe will be None."
            )
            return None

        return LoweringRecipe(
            partitioners=combined_partitioners or None,
            edge_transform_passes=all_edge_transform_passes or None,
            edge_manager_transform_passes=all_edge_manager_transform_passes or None,
            edge_compile_config=edge_compile_config or EdgeCompileConfig(),
            pre_partitioning_callback=combined_pre_partitioning_callback,
        )

    @staticmethod
    def _collect_lowering_fields(
        acc: "_CombineAccumulator", lr: "LoweringRecipe"
    ) -> None:
        """Accumulate fields from a single LoweringRecipe into acc."""
        if lr.partitioners:
            if isinstance(lr.partitioners, dict):
                for method_name, method_partitioners in lr.partitioners.items():
                    acc.partitioners_by_method.setdefault(method_name, []).extend(
                        method_partitioners
                    )
            else:
                acc.partitioners.extend(lr.partitioners)
        if lr.edge_transform_passes:
            acc.edge_transform_passes.extend(lr.edge_transform_passes)
        if lr.edge_manager_transform_passes:
            acc.edge_manager_transform_passes.extend(lr.edge_manager_transform_passes)
        if lr.pre_partitioning_callback:
            acc.pre_partitioning_callbacks.append(lr.pre_partitioning_callback)

    @staticmethod
    def _collect_quantization_fields(
        acc: "_CombineAccumulator", qr: "QuantizationRecipe"
    ) -> None:
        """Accumulate fields from a single QuantizationRecipe into acc."""
        if qr.quantizers:
            acc.quantizers.extend(qr.quantizers)
        if qr.ao_quantization_configs:
            acc.ao_quantization_configs.extend(qr.ao_quantization_configs)
        acc.is_qat_values.append(qr.is_qat)
        acc.dynamic_batch_size_values.append(qr.dynamic_batch_size)
        acc.train_fn_values.append(qr.train_fn)
        acc.qat_export_in_eval_mode_values.append(qr.qat_export_in_eval_mode)
        for name, value in qr.convert_kwargs.items():
            if name in acc.convert_kwargs and acc.convert_kwargs[name] != value:
                raise ValueError(
                    f"Cannot combine recipes with conflicting convert_kwargs for '{name}'."
                )
            acc.convert_kwargs[name] = value
        acc.calibration_inputs_fn_values.append(qr.calibration_inputs_fn)
        acc.preserve_ops_values.append(qr.preserve_ops)
        if qr.pre_prepare_passes:
            acc.pre_prepare_passes.extend(qr.pre_prepare_passes)
        if qr.post_prepare_passes:
            acc.post_prepare_passes.extend(qr.post_prepare_passes)
        if qr.pre_convert_passes:
            acc.pre_convert_passes.extend(qr.pre_convert_passes)
        if qr.post_convert_passes:
            acc.post_convert_passes.extend(qr.post_convert_passes)

    @classmethod
    def _collect_recipe_fields(
        cls,
        backend_recipes: "List[ExportRecipe]",
    ) -> "_CombineAccumulator":
        """
        Iterate over all recipes and accumulate their fields into a single
        _CombineAccumulator for later merging.
        """
        acc = _CombineAccumulator()

        for recipe in backend_recipes:
            if recipe.aten_transform_passes:
                acc.pre_edge_passes.extend(recipe.aten_transform_passes)
            if recipe.source_transform_passes:
                acc.source_transform_passes.extend(recipe.source_transform_passes)
            if recipe.pre_trace_hooks:
                acc.pre_trace_hooks.extend(recipe.pre_trace_hooks)

            if lr := recipe.lowering_recipe:
                cls._collect_lowering_fields(acc, lr)

            if qr := recipe.quantization_recipe:
                cls._collect_quantization_fields(acc, qr)

            acc.strict_values.append(recipe.strict)
            acc.mode_values.append(recipe.mode)
            acc.pipeline_stages_values.append(
                tuple(recipe.pipeline_stages) if recipe.pipeline_stages else None
            )
            acc.source_transform_in_place_values.append(
                recipe.source_transform_in_place
            )
            acc.release_intermediate_artifacts_values.append(
                recipe.release_intermediate_artifacts
            )
            acc.generate_etrecord_values.append(recipe.generate_etrecord)

            # Use the executorch_backend_config from the first recipe that supplies one.
            if acc.backend_config is None and recipe.executorch_backend_config:
                acc.backend_config = copy.deepcopy(recipe.executorch_backend_config)

        return acc

    @classmethod
    def _combine_recipes(
        cls, backend_recipes: "List[ExportRecipe]", recipe_name: "Optional[str]" = None
    ) -> "ExportRecipe":
        """
        Util to combine multiple backend recipes into a single multi-backend recipe.

        Args:
            backend_recipes: List of ExportRecipe objects to combine
            recipe_name: Optional name for the combined recipe

        Returns:
            Combined ExportRecipe for multi-backend deployment
        """
        acc = cls._collect_recipe_fields(backend_recipes)

        # Validate scalar fields that must agree across all recipes.
        cls._assert_scalar_fields_agree("strict", acc.strict_values)
        cls._assert_scalar_fields_agree("mode", acc.mode_values)
        cls._assert_scalar_fields_agree("pipeline_stages", acc.pipeline_stages_values)
        cls._assert_scalar_fields_agree(
            "source_transform_in_place", acc.source_transform_in_place_values
        )
        cls._assert_scalar_fields_agree(
            "release_intermediate_artifacts",
            acc.release_intermediate_artifacts_values,
        )

        combined_quantization_recipe = cls._combine_quantization_recipe(
            is_qat_values=acc.is_qat_values,
            dynamic_batch_size_values=acc.dynamic_batch_size_values,
            train_fn_values=acc.train_fn_values,
            calibration_inputs_fn_values=acc.calibration_inputs_fn_values,
            preserve_ops_values=acc.preserve_ops_values,
            all_quantizers=acc.quantizers,
            all_ao_quantization_configs=acc.ao_quantization_configs,
            all_pre_prepare_passes=acc.pre_prepare_passes,
            all_post_prepare_passes=acc.post_prepare_passes,
            all_pre_convert_passes=acc.pre_convert_passes,
            all_post_convert_passes=acc.post_convert_passes,
            qat_export_in_eval_mode_values=acc.qat_export_in_eval_mode_values,
            convert_kwargs=acc.convert_kwargs,
        )

        if combined_quantization_recipe is not None:
            active = [
                r.quantization_recipe
                for r in backend_recipes
                if r.quantization_recipe is not None
            ]
            combined_quantization_recipe.requires_calibration = any(
                r.requires_calibration for r in active if r.quantizers
            )
            scopes = [r.method_names for r in active]
            cls._assert_scalar_fields_agree("method_names", scopes)
            combined_quantization_recipe.method_names = scopes[0]
            transforms = [r.quantizer_transform for r in active if r.quantizers]
            cls._assert_scalar_fields_agree("quantizer_transform", transforms)
            combined_quantization_recipe.quantizer_transform = (
                transforms[0] if transforms else None
            )
            calibration = {}
            for recipe in active:
                for name, factory in (
                    recipe.calibration_inputs_by_method or {}
                ).items():
                    if name in calibration and calibration[name] is not factory:
                        raise ValueError(
                            f"Conflicting calibration inputs for method {name!r}"
                        )
                    calibration[name] = factory
            combined_quantization_recipe.calibration_inputs_by_method = (
                calibration or None
            )

        combined_lowering_recipe = cls._combine_lowering_recipe(
            backend_recipes=backend_recipes,
            all_partitioners=acc.partitioners,
            all_partitioners_by_method=acc.partitioners_by_method,
            all_edge_transform_passes=acc.edge_transform_passes,
            all_edge_manager_transform_passes=acc.edge_manager_transform_passes,
            all_pre_partitioning_callbacks=acc.pre_partitioning_callbacks,
        )

        recipe_name = recipe_name or "_".join(
            [r.name for r in backend_recipes if r.name is not None]
        )
        # All pipeline_stages values are equal (enforced above); use the first non-None one.
        shared_pipeline_stages = next(
            (r.pipeline_stages for r in backend_recipes if r.pipeline_stages), None
        )
        return cls(
            name=recipe_name,
            quantization_recipe=combined_quantization_recipe,
            aten_transform_passes=acc.pre_edge_passes or None,
            source_transform_passes=acc.source_transform_passes or None,
            pre_trace_hooks=acc.pre_trace_hooks or None,
            release_intermediate_artifacts=(
                acc.release_intermediate_artifacts_values[0]
                if acc.release_intermediate_artifacts_values
                else False
            ),
            lowering_recipe=combined_lowering_recipe,
            executorch_backend_config=acc.backend_config,
            pipeline_stages=shared_pipeline_stages,
            strict=acc.strict_values[0] if acc.strict_values else True,
            mode=acc.mode_values[0] if acc.mode_values else Mode.RELEASE,
            source_transform_in_place=(
                acc.source_transform_in_place_values[0]
                if acc.source_transform_in_place_values
                else False
            ),
            # OR semantics: generate ETRecord when at least one recipe requests it.
            generate_etrecord=any(acc.generate_etrecord_values),
        )
