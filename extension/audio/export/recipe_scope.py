# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from functools import partial

from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer
from executorch.extension.export_util.weight_producers import module_kind
from torch.fx import Node
from torchao.quantization.pt2e.quantizer import ComposableQuantizer, Quantizer
from torchao.quantization.quant_api import (
    _is_linear,
    Int8DynamicActivationInt8WeightConfig,
    Int8DynamicActivationIntxWeightConfig,
)

from .adapter import MethodQuantInfo
from .quantization import method_scopes, RecipeScope


def _ao_filter(module, fqn, *, kinds, original):
    return module_kind(module) in kinds and original(module, fqn)


def _module_path(node: Node) -> str | None:
    stack = node.meta.get("nn_module_stack", {})
    return next(reversed(stack.values()))[0] if stack else None


def _scope_xnnpack(
    quantizer: Quantizer, node_in_scope: Callable[[Node], bool]
) -> Quantizer:
    if isinstance(quantizer, XNNPACKQuantizer):
        return quantizer.with_annotation_scope(node_in_scope)
    if type(quantizer) is ComposableQuantizer:
        return ComposableQuantizer(
            [_scope_xnnpack(child, node_in_scope) for child in quantizer.quantizers]
        )
    return quantizer


class _ScopedQuantizer(Quantizer):
    def __init__(self, quantizer, paths, info, report):
        self.quantizer = (
            quantizer
            if paths is RecipeScope.whole_method
            else _scope_xnnpack(quantizer, lambda node: _module_path(node) in paths)
        )
        self.paths = paths
        self.info = info
        self.report = report

    def transform_for_annotation(self, model):
        return self.quantizer.transform_for_annotation(model)

    def annotate(self, model):
        model = self.quantizer.annotate(model)
        for node in model.graph.nodes:
            path = _module_path(node)
            if self.paths is not RecipeScope.whole_method and path not in self.paths:
                node.meta.pop("quantization_annotation", None)
            elif (
                node.op == "call_function"
                and node.meta.get("quantization_annotation") is not None
            ):
                self.report[path or ""] = self.info
        return model

    def validate(self, model):
        self.quantizer.validate(model)

    def prepare_obs_or_fq_callback(self, model, observers):
        self.quantizer.prepare_obs_or_fq_callback(model, observers)


def _scope_ao(config, modules, scopes, dynamic):
    groups = defaultdict(list)
    for name, kinds in scopes.items():
        if config.method_names is None or name in config.method_names:
            groups[
                (
                    RecipeScope.whole_method
                    if kinds is RecipeScope.whole_method
                    else frozenset(kinds)
                )
            ].append(name)
    for kinds, names in groups.items():
        check = config.filter_fn or _is_linear
        if kinds is not RecipeScope.whole_method:
            check = partial(_ao_filter, kinds=kinds, original=check)
        selected_methods = set()
        for name in names:
            selected = any(
                check(module, path) for path, module in modules[name].named_modules()
            )
            if selected or kinds is RecipeScope.whole_method:
                selected_methods.add(name)
            if not selected:
                continue
            if isinstance(
                config.ao_base_config,
                (
                    Int8DynamicActivationIntxWeightConfig,
                    Int8DynamicActivationInt8WeightConfig,
                ),
            ):
                dynamic.add(name)
        if selected_methods:
            yield replace(
                config,
                method_names=frozenset(selected_methods),
                filter_fn=(
                    config.filter_fn if kinds is RecipeScope.whole_method else check
                ),
            )


def scoped_recipe(
    bundle, qr, synthetic, annotations, scope, observed, calibration_inputs
):
    scopes = {
        name: kinds
        for name, kinds in method_scopes(scope, bundle.methods).items()
        if qr.method_names is None or name in qr.method_names
    }
    if not scopes:
        raise ValueError("The recipe and quantization scope have no methods in common")
    if any(observed.get(name) for name in scopes):
        raise ValueError(
            "Use either prepared quantized weights or a quantized export recipe"
        )
    dynamic = set()
    configs = [
        scoped
        for config in qr.ao_quantization_configs or ()
        for scoped in _scope_ao(config, bundle.modules, scopes, dynamic)
    ]
    if qr.ao_quantization_configs and not configs:
        raise ValueError("The AO quantization config selects no modules in scope")

    def scoped(method, quantizer):
        if qr.quantizer_transform is not None:
            quantizer = qr.quantizer_transform(method, quantizer)
        info = (
            MethodQuantInfo("pt2e_static", "static_int8")
            if qr.requires_calibration
            else MethodQuantInfo("pt2e_dynamic", "dynamic_int8")
        )
        kinds = scopes[method]
        paths = (
            RecipeScope.whole_method
            if kinds is RecipeScope.whole_method
            else {
                path
                for path, module in bundle.methods[method].module.named_modules(
                    remove_duplicate=False
                )
                if module_kind(module) in kinds
            }
        )
        return _ScopedQuantizer(
            quantizer, paths, info, annotations.setdefault(method, {})
        )

    factories = {
        **(qr.calibration_inputs_by_method or {}),
        **(calibration_inputs or {}),
    }
    recipe = replace(
        qr,
        method_names=frozenset(scopes),
        ao_quantization_configs=configs or None,
        calibration_inputs_by_method=factories or None,
        quantizer_transform=scoped if qr.quantizers else qr.quantizer_transform,
    )
    if recipe.quantizers and not recipe.is_qat:
        if not recipe.requires_calibration:
            dynamic.update(scopes)
        elif not synthetic:
            missing = sorted(
                name for name in scopes if recipe.calibration_factory_for(name) is None
            )
            if missing:
                raise ValueError(
                    f"Representative calibration inputs required for {missing}; use allow_synthetic_calibration for synthetic examples"
                )
    return recipe, dynamic
