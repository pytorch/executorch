# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apply precision and quantization policies to the methods declared by an adapter."""

from __future__ import annotations

from collections.abc import Mapping, Set
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TypeAlias

import torch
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
from .schemes import (
    ActivationMode as ActivationMode,
    ActivationQuant as ActivationQuant,
    QuantScheme,
    QuantScheme4w as QuantScheme4w,
    QuantScheme8a4w as QuantScheme8a4w,
    QuantScheme8da4w as QuantScheme8da4w,
    QuantScheme8da8w as QuantScheme8da8w,
    QuantScheme8w as QuantScheme8w,
    QuantSchemeFPA4W as QuantSchemeFPA4W,
    QuantSchemeNVFP4 as QuantSchemeNVFP4,
)
from .weight_producers import (
    ModuleKind,
    Scheme as Scheme,
    WeightProducer,
    module_kind,
    weight_producer,
)

_PRECISION_TYPES = (nn.Linear, nn.Embedding, nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d)


class RecipeScope(Enum):
    """Let the backend consider functional operations as well as module calls."""

    whole_method = "all"
    all = whole_method  # Compatibility with QuantScope.all.


QuantScope = RecipeScope
MethodScope: TypeAlias = RecipeScope | Set[ModuleKind | str]
Scope: TypeAlias = RecipeScope | Mapping[str, MethodScope]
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
    """Apply weight schemes to the selected methods. Omit methods to select all.

    For example, QuantPlan(methods={"stream"}, linear=QuantScheme8da4w(),
    embedding=QuantScheme4w(weight_granularity=PerGroup(64))).
    String presets also accept the CLI's shared group_size override.
    """

    linear: QuantScheme | str | None = None
    embedding: QuantScheme | str | None = None
    group_size: int | None = None
    # Kept for callers using the original positional or per-kind scope.
    scope: Scope = RecipeScope.whole_method
    overrides: Mapping[str, _MethodOverride] = field(default_factory=dict)
    methods: Set[str] | None = None

    def scheme(self, method: str, kind: ModuleKind) -> QuantScheme | str | None:
        override = _by_kind(self.overrides.get(method, {}))
        return override.get(
            kind,
            {ModuleKind.linear: self.linear, ModuleKind.embedding: self.embedding}.get(
                kind
            ),
        )

    def scopes(
        self, methods: Mapping[str, PreparedMethod]
    ) -> Mapping[str, MethodScope]:
        scope = self.scope
        if self.methods is not None:
            scope = dict.fromkeys(self.methods, RecipeScope.whole_method)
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
        if self.methods is not None and (
            self.scope is not RecipeScope.whole_method
            or not isinstance(self.methods, Set)
            or not self.methods
        ):
            raise ValueError("Pass a nonempty set of methods or a legacy scope")
        selections = [
            (ModuleKind.linear, self.linear),
            (ModuleKind.embedding, self.embedding),
        ]
        for override in self.overrides.values():
            selections.extend(_by_kind(override).items())
        producers = [
            weight_producer(backend, ModuleKind(kind), scheme, self.group_size)
            for kind, scheme in selections
            if scheme is not None
        ]
        if self.group_size is not None and not producers:
            raise ValueError("--quantize-group-size requires a weight scheme")
        if dtype not in (None, "fp32", "bf16"):
            raise ValueError(f"Unknown dtype {dtype!r}")
        if dtype == "bf16" and backend not in ("portable", "cuda", "mlx"):
            raise ValueError(f"--dtype bf16 is unsupported on {backend}")
        if any(p.requires_bf16 for p, _ in producers):
            if dtype == "fp32":
                raise ValueError("CUDA packed 4w requires bf16")
            return "bf16"
        return dtype or "fp32"


def weight_info(weight) -> MethodQuantInfo | None:
    if not isinstance(weight, TorchAOBaseTensor):
        return None
    from executorch.extension.llm.export import (
        ExportableGGUFTensor,
        ExportableInt4Tensor,
        ExportableNVFP4Tensor,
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

    def forward(self, x):
        if x.is_floating_point():
            return self.inner(x.to(self.dtype)).to(x.dtype)
        return self.inner(x).float()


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


def _weight_selections(bundle, plan, observed):
    chosen: dict[str, dict[str, tuple[WeightProducer, int | None]]] = {}
    for method, kinds in plan.scopes(bundle.methods).items():
        producers = {
            kind: weight_producer(bundle.target.backend, kind, scheme, plan.group_size)
            for kind in ModuleKind
            if (kinds is RecipeScope.whole_method or kind in kinds)
            and (scheme := plan.scheme(method, kind)) is not None
        }
        for path, module in bundle.methods[method].module.named_modules(
            remove_duplicate=False
        ):
            kind = module_kind(module)
            if kind is None or kind not in producers:
                continue
            producer, group = producers[kind]
            if not producer.supports_shape(module, path, group):
                continue
            if path in observed.get(method, {}):
                raise ValueError(f"{method}.{path} already has quantized weights")
            chosen.setdefault(method, {})[path] = (producer, group)
    return chosen


def _quantize_method(method: PreparedMethod, name, selections, bf16, precision_types):
    original = method.module
    device = next((p.device for p, _ in selections.values() if p.device), None)
    # A caller can hold aliases outside the bundle. Borrow only parameters that
    # no transform can write, cast or move.
    memo = {}
    if not (bf16 or device):
        touched = {
            id(p)
            for path in selections
            for p in original.get_submodule(path).parameters()
        }
        memo = {id(p): p for p in original.parameters() if id(p) not in touched}
    module = deepcopy(original, memo)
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


def quantize(
    bundle: AudioExportBundle, plan: QuantPlan, *, dtype: str | None = None
) -> QuantizedAudio:
    """Transform private copies of selected methods. Untouched weights can be shared."""
    precision = plan.validate(bundle.target.backend, dtype)
    observed = inspect_quantization(bundle)
    chosen = _weight_selections(bundle, plan, observed)
    methods = bundle.methods.copy()
    for name, method in methods.items():
        selections = chosen.get(name, {})
        bf16 = dtype == "bf16" or any(p.requires_bf16 for p, _ in selections.values())
        if selections or bf16:
            methods[name], converted = _quantize_method(
                method, name, selections, bf16, bundle.precision_types
            )
            if converted:
                observed.setdefault(name, {}).update(converted)
    native = bundle.target.runtime == "ptn"
    metadata = dict(bundle.metadata if native else bundle.manifest_extra)
    if plan.linear is not None:
        producer, group = weight_producer(
            bundle.target.backend, ModuleKind.linear, plan.linear, plan.group_size
        )
        metadata.update(quantize=producer.scheme.value, qlinear=producer.scheme.value)
        if native or "quantize_group_size" in metadata:
            metadata["quantize_group_size"] = group
    if native and plan.embedding is not None:
        producer, _ = weight_producer(
            bundle.target.backend, ModuleKind.embedding, plan.embedding, plan.group_size
        )
        metadata["qembedding"] = producer.scheme.value
    if not native and (dtype or precision == "bf16"):
        metadata["dtype"] = precision
    return QuantizedAudio(
        replace(
            bundle,
            methods=methods,
            metadata=metadata if native else bundle.metadata,
            manifest_extra=bundle.manifest_extra if native else metadata,
        ),
        observed,
    )
