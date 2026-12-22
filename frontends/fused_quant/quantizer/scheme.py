# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
from collections.abc import Callable, Iterable

from executorch.frontends.fused_quant.quantizer.quantizer import (
    FusedQuantQuantizer,
    keep_in_float,
    module_fqn_filter,
    module_type_filter,
    OpQuantizer,
    QuantizerBase,
    with_node_filter,
)
from torch import fx
from torch._ops import OpOverload
from torchao.quantization.pt2e.quantizer import QuantizationConfig


@dataclasses.dataclass(frozen=True)
class QuantizationRule:
    """One scope of a ``QuantizationScheme``: the nodes ``node_filter`` accepts
    are quantized with ``config``, or kept in float when it is None."""

    node_filter: Callable[[fx.Node], bool]
    config: QuantizationConfig | None
    description: str


class QuantizationScheme:
    """How to quantize a model, independent of any backend: a default config
    and scoped rules that override it.

    A rule set later takes precedence over one set earlier, and every rule over
    the default. A config of None keeps the nodes in float. Rules match nodes of
    the graph the quantizer annotates: core ATen, plus the ops the backend keeps
    whole. A backend resolves the scheme into its quantizer with
    ``build_fused_quant_quantizer``.
    """

    def __init__(self, default: QuantizationConfig | None) -> None:
        self.default = default
        self._rules: list[QuantizationRule] = []

    @property
    def rules(self) -> tuple[QuantizationRule, ...]:
        """The rules in the order they were set."""
        return tuple(self._rules)

    def set_module_name(
        self, pattern: str, config: QuantizationConfig | None
    ) -> "QuantizationScheme":
        """Nodes under a module whose FQN matches the regex pattern (see
        ``module_fqn_filter``)."""
        return self._add(module_fqn_filter(pattern), config, f"module name {pattern!r}")

    def set_module_type(
        self, module_type: type, config: QuantizationConfig | None
    ) -> "QuantizationScheme":
        """Nodes under a module of exactly module_type (see
        ``module_type_filter``)."""
        return self._add(
            module_type_filter(module_type),
            config,
            f"module type {module_type.__qualname__}",
        )

    def set_node_target(
        self, op: OpOverload, config: QuantizationConfig | None
    ) -> "QuantizationScheme":
        """Nodes calling op."""
        return self._add(lambda node: node.target == op, config, f"node target {op}")

    def set_node_filter(
        self,
        node_filter: Callable[[fx.Node], bool],
        config: QuantizationConfig | None,
        *,
        description: str | None = None,
    ) -> "QuantizationScheme":
        """Nodes node_filter accepts."""
        if description is None:
            description = f"node filter {getattr(node_filter, '__name__', node_filter)}"
        return self._add(node_filter, config, description)

    def _add(
        self,
        node_filter: Callable[[fx.Node], bool],
        config: QuantizationConfig | None,
        description: str,
    ) -> "QuantizationScheme":
        self._rules.append(QuantizationRule(node_filter, config, description))
        return self


def build_fused_quant_quantizer(
    scheme: QuantizationScheme,
    op_quantizers_for: Callable[[QuantizationConfig], Iterable[QuantizerBase]],
    *,
    prefix: Iterable[QuantizerBase] = (),
    suffix: Iterable[QuantizerBase] = (),
) -> FusedQuantQuantizer:
    """Resolve scheme into a backend's ``FusedQuantQuantizer``.

    ``op_quantizers_for(config)`` returns the backend's ``OpQuantizer``s for one
    config. Each rule, latest first, becomes those for its config restricted to
    its scope (``with_node_filter``), followed by those for ``scheme.default``,
    unscoped, if it is not None. A rule whose config is None instead becomes
    ``keep_in_float`` of the quantizers it takes precedence over, so
    ``op_quantizers_for`` is never called with None.

    ``prefix`` and ``suffix`` are the backend's quantizers that are not per op,
    such as rewrites ahead of annotation. They are added once, unscoped, around
    the others.
    """
    quantizers: list[QuantizerBase] = []
    if scheme.default is not None:
        quantizers = list(op_quantizers_for(scheme.default))
        for quantizer in quantizers:
            if not isinstance(quantizer, OpQuantizer):
                raise TypeError(f"{type(quantizer).__name__} is not an OpQuantizer")
    for rule in scheme.rules:
        scoped = (
            keep_in_float(quantizers, rule.node_filter)
            if rule.config is None
            else with_node_filter(op_quantizers_for(rule.config), rule.node_filter)
        )
        quantizers = [*scoped, *quantizers]
    return FusedQuantQuantizer([*prefix, *quantizers, *suffix])
