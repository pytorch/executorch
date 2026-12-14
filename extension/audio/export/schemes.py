# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Audio weight and activation quantization schemes and their named defaults."""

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
    """A weight layout and optional activation quantization. Omit activation for weight-only."""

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


class QuantScheme4w(QuantScheme):
    def __init__(self, *, weight_granularity: Granularity = PerGroup(32)):
        super().__init__(torch.int4, weight_granularity)


class QuantScheme8w(QuantScheme):
    def __init__(self, *, weight_granularity: Granularity = PerAxis(0)):
        super().__init__(torch.int8, weight_granularity)


class QuantScheme8da4w(QuantScheme):
    def __init__(
        self,
        *,
        weight_granularity: Granularity = PerGroup(32),
        activation_granularity: Granularity = PerToken(),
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
        weight_granularity: Granularity = PerGroup(32),
        activation_granularity: Granularity = PerTensor(),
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
        weight_granularity: Granularity = PerAxis(0),
        activation_granularity: Granularity = PerToken(),
    ):
        super().__init__(
            torch.int8,
            weight_granularity,
            ActivationQuant(torch.int8, ActivationMode.DYNAMIC, activation_granularity),
        )


class QuantSchemeNVFP4(QuantScheme):
    def __init__(self, *, weight_granularity: Granularity = PerGroup(16)):
        super().__init__(torch.float4_e2m1fn_x2, weight_granularity)


class QuantSchemeFPA4W(QuantScheme):
    def __init__(self, *, weight_granularity: Granularity = PerGroup(32)):
        super().__init__(torch.uint4, weight_granularity)
