# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Mapping, Set
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TypeAlias

import torch
from executorch.extension.export_util.quantization import (
    ActivationMode,
    ActivationQuant,
    QuantScheme,
    QuantScheme4w,
    QuantScheme8a4w,
    QuantScheme8da4w,
    QuantScheme8da8w,
    QuantScheme8w,
    QuantSchemeFPA4W,
    QuantSchemeNVFP4,
    Scheme,
)
from executorch.extension.export_util.weight_producers import (
    module_kind,
    ModuleKind,
    resolve_weight_dtype,
    weight_producer,
    WeightProducer,
)
from torch import nn
from torch.nn.utils import parametrize
from torchao.quantization import (
    Int4Tensor,
    Int4TilePackedTo4dTensor,
    Int8Tensor,
    IntxUnpackedToInt8Tensor,
)
from torchao.utils import TorchAOBaseTensor, UnwrapTensorSubclass

from .adapter import AudioExportBundle, MethodQuantInfo, PreparedMethod

__all__ = [
    "ActivationMode",
    "ActivationQuant",
    "MethodScope",
    "ModuleKind",
    "QuantPlan",
    "QuantScheme",
    "QuantScheme4w",
    "QuantScheme8a4w",
    "QuantScheme8da4w",
    "QuantScheme8da8w",
    "QuantScheme8w",
    "QuantSchemeFPA4W",
    "QuantSchemeNVFP4",
    "QuantScope",
    "QuantizedAudio",
    "RecipeScope",
    "Scheme",
    "Scope",
    "inspect_quantization",
    "inspect_weights",
    "method_scopes",
    "quantize",
    "weight_info",
]

_PRECISION_TYPES = (nn.Linear, nn.Embedding, nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d)


class RecipeScope(Enum):
    """Let the backend consider functional operations as well as module calls."""

    whole_method = "all"
    all = whole_method


QuantScope = RecipeScope
MethodScope: TypeAlias = RecipeScope | Set[ModuleKind | str]
Scope: TypeAlias = RecipeScope | Mapping[str, MethodScope]
_Producer: TypeAlias = tuple[WeightProducer, int | None]
_MethodOverride: TypeAlias = (
    QuantScheme | str | Mapping[ModuleKind | str, QuantScheme | str | None]
)


def _by_kind(
    override: _MethodOverride,
) -> Mapping[ModuleKind | str, QuantScheme | str | None]:
    return override if isinstance(override, Mapping) else {ModuleKind.linear: override}


def method_scopes(
    scope: Scope, methods: Mapping[str, PreparedMethod]
) -> Mapping[str, MethodScope]:
    if scope is RecipeScope.whole_method:
        return dict.fromkeys(methods, RecipeScope.whole_method)
    if not isinstance(scope, Mapping) or not scope:
        raise ValueError("A quantization scope must select at least one method")
    if unknown := scope.keys() - methods.keys():
        raise ValueError(f"Unknown quantization methods: {sorted(unknown)}")
    for method, kinds in scope.items():
        if kinds is RecipeScope.whole_method:
            continue
        if not isinstance(kinds, Set) or not kinds or not kinds <= set(ModuleKind):
            raise ValueError(f"Invalid module kinds for {method!r}: {kinds!r}")
    return scope


@dataclass(frozen=True)
class QuantPlan:
    """An explicit scope or method selection replaces the model's linear filter."""

    linear: QuantScheme | str | None = None
    embedding: QuantScheme | str | None = None
    group_size: int | None = None
    scope: Scope | None = None
    overrides: Mapping[str, _MethodOverride] = field(default_factory=dict)
    methods: Set[str] | None = None

    @property
    def has_schemes(self) -> bool:
        return bool(self.linear or self.embedding or self.overrides)

    @property
    def _defaults(self):
        return {ModuleKind.linear: self.linear, ModuleKind.embedding: self.embedding}

    def scheme(self, method: str, kind: ModuleKind) -> QuantScheme | str | None:
        override = _by_kind(self.overrides.get(method, {}))
        return override.get(kind, self._defaults.get(kind))

    def scopes(
        self, methods: Mapping[str, PreparedMethod]
    ) -> Mapping[str, MethodScope]:
        scope = self.scope
        if self.methods is not None:
            scope = dict.fromkeys(self.methods, RecipeScope.whole_method)
        elif scope is None:
            scope = RecipeScope.whole_method
        scopes = method_scopes(scope, methods)
        for method, override in self.overrides.items():
            kinds = _by_kind(override).keys()
            if method not in scopes or (
                scopes[method] is not RecipeScope.whole_method
                and not kinds <= scopes[method]
            ):
                raise ValueError(f"Quantization override outside scope for {method!r}")
        return scopes

    def validate(self, backend: str, dtype: str | None = None) -> str:
        return self.resolve(backend, dtype).effective_dtype

    def resolve(self, backend: str, dtype: str | None = None) -> _ResolvedQuantPlan:
        """Resolve defaults and explicit overrides before loading the model."""
        if self.methods is not None and (
            self.scope is not None
            or not isinstance(self.methods, Set)
            or not self.methods
        ):
            raise ValueError("Pass a nonempty set of methods or a legacy scope")

        def resolve_weights(schemes) -> dict[ModuleKind, _Producer | None]:
            weights = {}
            for key, scheme in schemes.items():
                kind = ModuleKind(key)
                weights[kind] = (
                    weight_producer(backend, kind, scheme, self.group_size)
                    if scheme is not None
                    else None
                )
            return weights

        defaults = resolve_weights(self._defaults)
        overrides = {
            method: resolve_weights(_by_kind(override))
            for method, override in self.overrides.items()
        }
        producers = [
            value
            for group in (defaults, *overrides.values())
            for value in group.values()
            if value is not None
        ]
        if self.group_size is not None and not producers:
            raise ValueError("--quantize-group-size requires a weight scheme")
        precision = resolve_weight_dtype(backend, dtype, producers)
        return _ResolvedQuantPlan(self, backend, dtype, precision, defaults, overrides)


def weight_info(weight) -> MethodQuantInfo | None:
    if not isinstance(weight, TorchAOBaseTensor):
        return None
    from executorch.extension.export_util.nvfp4 import ExportableNVFP4Tensor
    from executorch.extension.llm.export import (
        ExportableGGUFTensor,
        ExportableInt4Tensor,
    )

    if isinstance(weight, ExportableGGUFTensor):
        return MethodQuantInfo("gguf:" + weight.ggml_type)
    if isinstance(weight, (Int4Tensor, Int4TilePackedTo4dTensor)):
        return MethodQuantInfo("4w").with_block_size(weight.shape, weight.block_size)
    if isinstance(weight, ExportableInt4Tensor):
        return MethodQuantInfo("4w").with_block_size(
            weight.shape, (1, weight.group_size)
        )
    if isinstance(weight, ExportableNVFP4Tensor):
        return MethodQuantInfo("nvfp4").with_block_size(
            weight.shape, (1, weight.block_size)
        )
    if isinstance(weight, Int8Tensor):
        if weight.act_quant_kwargs is None:
            info = MethodQuantInfo("8w")
        elif weight.act_quant_scale is None:
            info = MethodQuantInfo("8da8w", "dynamic_int8")
        else:
            info = MethodQuantInfo(
                "Int8StaticActivationInt8WeightConfig", "static_int8"
            )
        return info.with_block_size(weight.shape, weight.block_size)
    if isinstance(weight, IntxUnpackedToInt8Tensor):
        dynamic = weight.activation_quantization is not None
        bits = str(weight.target_dtype).removeprefix("torch.int")
        return MethodQuantInfo(
            ("8da" if dynamic else "") + bits + "w",
            "dynamic_int8" if dynamic else "float",
        ).with_block_size(weight.shape, weight.block_size)
    return MethodQuantInfo(type(weight).__name__)


def _module_weight_info(module: nn.Module) -> MethodQuantInfo | None:
    if "packed_weights" in module._parameters:
        from torchao.experimental.quant_api import UIntxWeightOnlyQuantizedLinear

        if isinstance(module, UIntxWeightOnlyQuantizedLinear):
            rows, packed_width = module.packed_weights.shape
            return MethodQuantInfo(f"fpa{module.nbit}w").with_block_size(
                (rows, packed_width * 8 // module.nbit), (1, module.group_size)
            )
    weight = module._parameters.get("weight")
    if parametrize.is_parametrized(module, "weight"):
        transforms = module.parametrizations.weight
        if len(transforms) == 1 and isinstance(transforms[0], UnwrapTensorSubclass):
            weight = module.weight
    return weight_info(weight)


def inspect_weights(module: nn.Module, report: dict[str, MethodQuantInfo]) -> None:
    wrapped = {}
    for path, child in module.named_modules(remove_duplicate=False):
        if isinstance(child, _ComputeIn):
            wrapped[f"{path}.inner" if path else "inner"] = path
            continue
        path = wrapped.get(path, path)
        info = _module_weight_info(child)
        if info is not None and (info.block_size is not None or path not in report):
            report[path] = info


def inspect_quantization(
    bundle: AudioExportBundle,
) -> dict[str, dict[str, MethodQuantInfo]]:
    observed = {}
    for name, method in bundle.methods.items():
        weights = {}
        inspect_weights(method.module, weights)
        if weights:
            observed[name] = weights
    return observed


@dataclass(frozen=True)
class QuantizedAudio:
    bundle: AudioExportBundle
    method_quant: dict[str, dict[str, MethodQuantInfo]]


class _ComputeIn(nn.Module):
    def __init__(self, module, dtype):
        super().__init__()
        self.inner = module.to(dtype)
        self.dtype = dtype

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("inner"), name)

    def forward(self, x, *args, **kwargs):
        if x.is_floating_point():
            return self.inner(x.to(self.dtype), *args, **kwargs).to(x.dtype)
        return self.inner(x, *args, **kwargs).float()


def _precision(module, types):
    if isinstance(module, types):
        return _ComputeIn(module, torch.bfloat16)
    children = {}
    for name, child in module._modules.items():
        if child is not None:
            if child not in children:
                children[child] = _precision(child, types)
            module.set_submodule(name, children[child])
    return module


def _weight_selections(bundle, resolved: _ResolvedQuantPlan, observed):
    chosen: dict[str, dict[str, _Producer]] = {}
    plan = resolved.plan
    linear_filter = bundle.default_linear_filter
    if plan.scope is not None or plan.methods is not None:
        linear_filter = None
    for method, kinds in plan.scopes(bundle.methods).items():
        overrides = resolved.overrides.get(method, {})
        producers = resolved.defaults | overrides
        for path, module in bundle.methods[method].module.named_modules(
            remove_duplicate=False
        ):
            kind = module_kind(module)
            if kind is None or (
                kinds is not RecipeScope.whole_method and kind not in kinds
            ):
                continue
            selection = producers.get(kind)
            if selection is None:
                continue
            if (
                kind is ModuleKind.linear
                and linear_filter is not None
                and kind not in overrides
                and not linear_filter(method, path)
            ):
                continue
            producer, group = selection
            if not producer.supports_shape(module, path, group):
                continue
            if path in observed.get(method, {}):
                raise ValueError(f"{method}.{path} already has quantized weights")
            chosen.setdefault(method, {})[path] = selection
    return chosen


def _quantize_method(
    method: PreparedMethod, name, selections, bf16, precision_types, state
):
    original = method.module
    device = next((p.device for p, _ in selections.values() if p.device), None)
    shared_parameters = {}
    if not (bf16 or device):
        selected_parameter_ids = {
            id(p)
            for path in selections
            for p in original.get_submodule(path).parameters()
        }
        shared_parameters = {
            id(p): p
            for p in original.parameters()
            if id(p) not in selected_parameter_ids
        }
    module = deepcopy(original, shared_parameters | state)
    if device:
        module.to(device)
        method = replace(
            method,
            example_inputs=tuple(x.to(device) for x in method.example_inputs),
            follow_up_calls=tuple(
                step if callable(step) else tuple(x.to(device) for x in step)
                for step in method.follow_up_calls
            ),
        )
    if bf16:
        module = _precision(module, _PRECISION_TYPES + precision_types)
    observed = {}
    converted = {}
    for path, (producer, group) in selections.items():
        child = module.get_submodule(path)
        if isinstance(child, _ComputeIn):
            path_to_leaf = (path + "." if path else "") + "inner"
            child = child.inner
        else:
            path_to_leaf = path
        if child not in converted:
            converted[child] = producer.convert(child, group)
        replacement = converted[child]
        if replacement is not child:
            if path_to_leaf:
                module.set_submodule(path_to_leaf, replacement)
            else:
                module = replacement
        info = _module_weight_info(replacement)
        if info is None or info.scheme != producer.scheme.value:
            raise RuntimeError(
                f"{name}.{path} did not produce {producer.scheme.value} weights"
            )
        observed[path] = info
    return replace(method, module=module), observed


@dataclass(frozen=True)
class _ResolvedQuantPlan:
    plan: QuantPlan
    backend: str
    requested_dtype: str | None
    effective_dtype: str
    defaults: dict[ModuleKind, _Producer | None]
    overrides: dict[str, dict[ModuleKind, _Producer | None]]

    def apply(self, bundle: AudioExportBundle) -> QuantizedAudio:
        if bundle.target.backend != self.backend:
            raise ValueError(
                f"Quantization plan was resolved for {self.backend}, got {bundle.target.backend}"
            )
        observed = inspect_quantization(bundle)
        chosen = _weight_selections(bundle, self, observed)
        methods = bundle.methods.copy()
        state = {id(buffer): buffer.clone() for buffer in bundle.shared_state}
        bf16 = self.effective_dtype == "bf16"
        for name, method in methods.items():
            selections = chosen.get(name, {})
            if (
                selections
                or bf16
                or (state and any(id(b) in state for b in method.module.buffers()))
            ):
                methods[name], converted = _quantize_method(
                    method, name, selections, bf16, bundle.precision_types, state
                )
                if converted:
                    observed.setdefault(name, {}).update(converted)
        native = bundle.target.runtime == "ptn"
        metadata = dict(bundle.metadata if native else bundle.manifest_extra)
        if linear := self.defaults[ModuleKind.linear]:
            producer, group = linear
            metadata.update(
                quantize=producer.scheme.value, qlinear=producer.scheme.value
            )
            if native or "quantize_group_size" in metadata:
                metadata["quantize_group_size"] = group
        if native and (embedding := self.defaults[ModuleKind.embedding]):
            metadata["qembedding"] = embedding[0].scheme.value
        if not native and (self.requested_dtype or self.effective_dtype == "bf16"):
            metadata["dtype"] = self.effective_dtype
        return QuantizedAudio(
            replace(
                bundle,
                methods=methods,
                metadata=metadata if native else bundle.metadata,
                manifest_extra=bundle.manifest_extra if native else metadata,
            ),
            observed,
        )


def quantize(
    bundle: AudioExportBundle, plan: QuantPlan, *, dtype: str | None = None
) -> QuantizedAudio:
    """Transform private copies of selected methods. Untouched weights can be shared."""
    return plan.resolve(bundle.target.backend, dtype).apply(bundle)
