# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Float-to-weight conversions available to each audio export backend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from functools import cache, partial

import torch
from executorch.extension.llm.export.quantize import (
    _check_shape_compatible,
    _make_embedding_config,
    _make_linear_config,
)
from torch import nn
from torchao.core.config import AOBaseConfig
from torchao.quantization import Int8WeightOnlyConfig, quantize_
from torchao.quantization.granularity import (
    Granularity,
    PerAxis,
    PerGroup,
    PerRow,
    PerTensor,
    PerToken,
)

from .schemes import (
    ActivationQuant,
    QuantScheme,
    QuantScheme4w,
    QuantScheme8a4w,
    QuantScheme8da4w,
    QuantScheme8da8w,
    QuantScheme8w,
    QuantSchemeFPA4W,
    QuantSchemeNVFP4,
)


class Scheme(str, Enum):
    """CLI spellings for the named presets."""

    preset: type[QuantScheme]

    def __new__(cls, spelling: str, preset: type[QuantScheme]):
        member = str.__new__(cls, spelling)
        member._value_ = spelling
        member.preset = preset
        return member

    W4 = "4w", QuantScheme4w
    W8 = "8w", QuantScheme8w
    DA8_W4 = "8da4w", QuantScheme8da4w
    A8_W4 = "8a4w", QuantScheme8a4w
    DA8_W8 = "8da8w", QuantScheme8da8w
    NVFP4 = "nvfp4", QuantSchemeNVFP4
    FPA4W = "fpa4w", QuantSchemeFPA4W


class ModuleKind(str, Enum):
    linear = "linear"
    embedding = "embedding"
    conv = "conv"


def module_kind(module: nn.Module) -> ModuleKind | None:
    if isinstance(module, nn.Linear):
        return ModuleKind.linear
    if isinstance(module, nn.Embedding):
        return ModuleKind.embedding
    if isinstance(module, (nn.Conv1d, nn.Conv2d)):
        return ModuleKind.conv
    return None


def _mlx_int4(group_size: int):
    from torchao.quantization import IntxWeightOnlyConfig
    from torchao.quantization.quant_primitives import MappingType

    return IntxWeightOnlyConfig(
        weight_dtype=torch.int4,
        granularity=PerGroup(group_size) if group_size else PerAxis(0),
        mapping_type=MappingType.ASYMMETRIC,
    )


def _metal_int4(group_size: int):
    import torchao.experimental.ops.mps  # noqa: F401
    from torchao.experimental.quant_api import UIntxWeightOnlyConfig

    return UIntxWeightOnlyConfig(
        group_size=group_size, bitwidth=4, uintx_choose_qparams_algorithm="hqq"
    )


@dataclass(frozen=True)
class WeightProducer:
    scheme: Scheme
    config: Callable[[int], AOBaseConfig]
    group_multiple: int = 1
    groups: tuple[int, ...] = ()
    width_multiple: int = 1
    device: str | None = None
    requires_bf16: bool = False
    per_tensor_config: Callable[[], AOBaseConfig] | None = None

    def group_size(self, granularity: Granularity, target: str) -> int | None:
        if self.per_tensor_config is not None and isinstance(granularity, PerTensor):
            return None
        if isinstance(granularity, PerGroup) and granularity.group_size > 0:
            group = granularity.group_size
        elif granularity in (PerAxis(0), PerAxis(-2), PerRow(-1), PerRow(1)):
            group = 0
        else:
            raise ValueError(
                f"Unsupported weight granularity {granularity!r} for {target}"
            )
        if self.groups and group not in self.groups:
            raise ValueError(
                f"{target} group size must be one of {self.groups}, got {group}"
            )
        if group % self.group_multiple:
            raise ValueError(
                f"{target} group size must be a nonnegative multiple of {self.group_multiple}, got {group}"
            )
        return group

    def supports_shape(self, module: nn.Module, path: str, group: int | None) -> bool:
        if module.weight.shape[-1] % self.width_multiple:
            return False
        return group is None or _check_shape_compatible(
            module, path, self.scheme.value, group, skip_incompatible_shapes=True
        )

    def convert(self, module: nn.Module, group: int | None) -> nn.Module:
        # Some TorchAO handlers return a replacement module, including Metal's packed Linear.
        holder = nn.Sequential(module)
        if group is None:
            assert self.per_tensor_config is not None
            config = self.per_tensor_config()
        else:
            config = self.config(group)
        quantize_(holder, config, filter_fn=lambda child, _: child is module)
        return holder[0]


@cache
def _producers() -> dict[tuple[str, ModuleKind], tuple[WeightProducer, ...]]:
    def linear(scheme, **kwargs):
        return WeightProducer(
            scheme, partial(_make_linear_config, scheme.value), **kwargs
        )

    def embedding(scheme, **kwargs):
        return WeightProducer(
            scheme, partial(_make_embedding_config, scheme.value), **kwargs
        )

    native = {"group_multiple": 32, "width_multiple": 32}
    packed_groups = (32, 64, 128, 256)
    tensorwise_int8 = partial(Int8WeightOnlyConfig, granularity=PerTensor())
    return {
        ("portable", ModuleKind.linear): (
            WeightProducer(
                Scheme.W8,
                lambda _: Int8WeightOnlyConfig(granularity=PerRow()),
                groups=(0,),
                per_tensor_config=tensorwise_int8,
            ),
        ),
        ("native", ModuleKind.linear): tuple(
            linear(s, **native)
            for s in (Scheme.W4, Scheme.W8, Scheme.DA8_W4, Scheme.DA8_W8)
        ),
        ("native", ModuleKind.embedding): tuple(
            embedding(s, **native) for s in (Scheme.W4, Scheme.W8)
        ),
        ("xnnpack", ModuleKind.linear): (linear(Scheme.DA8_W4), linear(Scheme.DA8_W8)),
        ("cuda", ModuleKind.linear): (
            WeightProducer(
                Scheme.W4,
                partial(_make_linear_config, "4w", packing_format="tile_packed_to_4d"),
                groups=packed_groups,
                device="cuda",
                requires_bf16=True,
            ),
            linear(Scheme.W8),
            linear(Scheme.NVFP4, groups=(16,), device="cuda"),
        ),
        ("cuda", ModuleKind.embedding): (
            embedding(Scheme.NVFP4, groups=(16,), device="cuda"),
        ),
        ("mlx", ModuleKind.linear): (
            WeightProducer(Scheme.W4, _mlx_int4),
            linear(Scheme.W8, per_tensor_config=tensorwise_int8),
        ),
        ("webgpu", ModuleKind.linear): (linear(Scheme.W4),),
        ("vulkan", ModuleKind.linear): (linear(Scheme.W4),),
        ("mps", ModuleKind.linear): (
            WeightProducer(Scheme.FPA4W, _metal_int4, groups=packed_groups),
        ),
    }


def supported_schemes(backend: str, kind: ModuleKind) -> tuple[Scheme, ...]:
    return tuple(p.scheme for p in _producers().get((backend, kind), ()))


def weight_producer(
    backend: str,
    kind: ModuleKind,
    scheme: QuantScheme | str,
    group_size: int | None = None,
) -> tuple[WeightProducer, int | None]:
    """Resolve a full scheme or a CLI preset to an executable conversion."""
    if not isinstance(scheme, (str, QuantScheme)):
        raise TypeError(f"Expected a QuantScheme or CLI spelling, got {scheme!r}")
    if isinstance(scheme, QuantScheme) and group_size is not None:
        raise ValueError(
            "Set weight_granularity on the QuantScheme instead of group_size"
        )
    producers = _producers().get((backend, kind), ())
    for producer in producers:
        default = producer.scheme.preset()
        if isinstance(scheme, str):
            if scheme != producer.scheme:
                continue
            granularity = default.weight_granularity
            if group_size is not None:
                granularity = PerAxis(0) if group_size == 0 else PerGroup(group_size)
        else:
            if scheme.weight_dtype != default.weight_dtype or not _matches_activation(
                scheme.activation, default.activation
            ):
                continue
            granularity = scheme.weight_granularity
        target = f"{backend} {kind.value} {producer.scheme.value}"
        return producer, producer.group_size(granularity, target)
    supported = ", ".join(p.scheme.value for p in producers) or "none"
    raise ValueError(
        f"Unsupported --quantize scheme {scheme!r} for {backend} {kind.value}. Supported presets: {supported}"
    )


def _matches_activation(
    request: ActivationQuant | None, default: ActivationQuant | None
) -> bool:
    if request is not None and request.granularity == PerRow(-1):
        request = replace(request, granularity=PerToken())
    return request == default
