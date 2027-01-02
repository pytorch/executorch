# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchAO quantization presets and weight configurations for export."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch
from torchao.quantization.granularity import (
    Granularity,
    PerAxis,
    PerGroup,
    PerTensor,
    PerToken,
)


class ActivationMode(str, Enum):
    DYNAMIC = "dynamic"
    STATIC = "static"


@dataclass(frozen=True)
class ActivationQuant:
    dtype: torch.dtype
    mode: ActivationMode
    granularity: Granularity


@dataclass(frozen=True)
class QuantScheme:
    weight_dtype: torch.dtype
    weight_granularity: Granularity
    activation: ActivationQuant | None = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QuantScheme):
            return NotImplemented
        return (
            self.weight_dtype == other.weight_dtype
            and self.weight_granularity == other.weight_granularity
            and self.activation == other.activation
        )


_GROUP_32 = PerGroup(32)
_GROUP_16 = PerGroup(16)
_PER_CHANNEL = PerAxis(0)
_PER_TOKEN = PerToken()
_PER_TENSOR = PerTensor()


class QuantScheme4w(QuantScheme):
    def __init__(self, *, weight_granularity: Granularity = _GROUP_32):
        super().__init__(torch.int4, weight_granularity)


class QuantScheme8w(QuantScheme):
    def __init__(self, *, weight_granularity: Granularity = _PER_CHANNEL):
        super().__init__(torch.int8, weight_granularity)


class QuantScheme8da4w(QuantScheme):
    def __init__(
        self,
        *,
        weight_granularity: Granularity = _GROUP_32,
        activation_granularity: Granularity = _PER_TOKEN,
    ):
        super().__init__(
            torch.int4,
            weight_granularity,
            ActivationQuant(torch.int8, ActivationMode.DYNAMIC, activation_granularity),
        )


class QuantScheme8a4w(QuantScheme):
    def __init__(
        self,
        *,
        weight_granularity: Granularity = _GROUP_32,
        activation_granularity: Granularity = _PER_TENSOR,
    ):
        super().__init__(
            torch.int4,
            weight_granularity,
            ActivationQuant(torch.int8, ActivationMode.STATIC, activation_granularity),
        )


class QuantScheme8da8w(QuantScheme):
    def __init__(
        self,
        *,
        weight_granularity: Granularity = _PER_CHANNEL,
        activation_granularity: Granularity = _PER_TOKEN,
    ):
        super().__init__(
            torch.int8,
            weight_granularity,
            ActivationQuant(torch.int8, ActivationMode.DYNAMIC, activation_granularity),
        )


class QuantSchemeNVFP4(QuantScheme):
    def __init__(self, *, weight_granularity: Granularity = _GROUP_16):
        super().__init__(torch.float4_e2m1fn_x2, weight_granularity)


class QuantSchemeFPA4W(QuantScheme):
    def __init__(self, *, weight_granularity: Granularity = _GROUP_32):
        super().__init__(torch.uint4, weight_granularity)


class Scheme(str, Enum):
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


def default_group_size(config_name: str) -> int:
    """Return the preset group size, or zero for per-channel weights."""
    granularity = Scheme(config_name).preset().weight_granularity
    return granularity.group_size if isinstance(granularity, PerGroup) else 0


def weight_granularity(group_size: int) -> Granularity:
    return PerAxis(0) if group_size == 0 else PerGroup(group_size)


def _nvfp4_config():
    from .nvfp4 import ExportableNVFP4Config

    return ExportableNVFP4Config(use_per_tensor_scale=False)


def make_linear_config(config_name: str, group_size: int, packing_format=None):
    """Build the TorchAO configuration for a linear layer."""
    from torchao.quantization.quant_api import (
        Int4WeightOnlyConfig,
        Int8DynamicActivationIntxWeightConfig,
        IntxWeightOnlyConfig,
    )

    if config_name == "nvfp4":
        assert group_size == 16, "NVFP4 requires group_size=16"
        return _nvfp4_config()
    if config_name == "fpa4w":
        import torchao.experimental.ops.mps  # noqa: F401
        from torchao.experimental.quant_api import UIntxWeightOnlyConfig

        return UIntxWeightOnlyConfig(
            group_size=group_size, bitwidth=4, uintx_choose_qparams_algorithm="hqq"
        )
    if config_name == "4w" and packing_format:
        return Int4WeightOnlyConfig(
            group_size=group_size,
            int4_packing_format=packing_format,
            int4_choose_qparams_algorithm="hqq",
        )
    if config_name in ("4w", "8w"):
        return IntxWeightOnlyConfig(
            weight_dtype=Scheme(config_name).preset().weight_dtype,
            granularity=weight_granularity(group_size),
            intx_choose_qparams_algorithm="hqq_scale_only",
        )
    if config_name in ("8da4w", "8da8w"):
        return Int8DynamicActivationIntxWeightConfig(
            weight_dtype=Scheme(config_name).preset().weight_dtype,
            weight_granularity=weight_granularity(group_size),
            intx_choose_qparams_algorithm="hqq_scale_only",
        )
    raise ValueError(f"Unsupported qlinear_config: {config_name}")


def make_embedding_config(config_name: str, group_size: int):
    """Build the TorchAO configuration for an embedding table."""
    if group_size % 2:
        raise AssertionError("Embedding group size must be a multiple of 2.")
    if config_name == "nvfp4":
        return _nvfp4_config()
    if config_name in ("4w", "8w"):
        return make_linear_config(config_name, group_size)
    raise ValueError(f"Unsupported qembedding_config: {config_name}")


def check_shape_compatible(
    module: torch.nn.Module,
    fqn: str,
    config_name: str,
    group_size: int,
    skip_incompatible_shapes: bool,
) -> bool:
    """Check shape compatibility. Returns True if compatible, False if skipped.

    Raises RuntimeError if incompatible and skip_incompatible_shapes is False.
    """
    shape = module.weight.shape
    if config_name == "nvfp4":
        compatible = shape[-2] % group_size == 0 and shape[-1] % group_size == 0
    elif config_name == "fpa4w":
        # MPS UIntx kernel requires N % 4 == 0 when M > 1 (e.g. prefill)
        compatible = shape[-1] % group_size == 0 and shape[-2] % 4 == 0
    elif group_size != 0:
        compatible = shape[-1] % group_size == 0
    else:
        compatible = True

    if compatible:
        return True
    if not skip_incompatible_shapes:
        raise RuntimeError(
            f"Layer {fqn} has weight shape {shape} "
            f"incompatible with {config_name} (group_size={group_size}). "
            f"Use skip_incompatible_shapes=True to skip instead of failing."
        )
    print(
        f"  Skipping {fqn}: weight shape {shape} "
        f"incompatible with {config_name} (group_size={group_size})"
    )
    return False
