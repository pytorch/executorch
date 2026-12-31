# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from abc import ABC, abstractmethod

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Generic, Literal, TypeVar

from torch import nn, Tensor
from torch.export import Dim
from torch.utils._pytree import tree_leaves

from .spec import Asset, HubFile


@dataclass(frozen=True)
class TargetProfile:
    backend: str
    runtime: Literal["pte", "ptn"] = "pte"

    @classmethod
    def for_backend(cls, backend: str) -> TargetProfile:
        return cls(backend, "ptn" if backend == "native" else "pte")


@dataclass(frozen=True)
class MethodQuantInfo:
    """A group_size of zero denotes per-channel weights."""

    scheme: str
    activation: Literal["float", "dynamic_int8", "static_int8"] = "float"
    group_size: int | None = None
    granularity: (
        Literal["per_tensor", "per_channel", "per_group", "per_block"] | None
    ) = None
    block_size: tuple[int, ...] | None = None

    def with_block_size(
        self, shape: Sequence[int], block_size: Sequence[int]
    ) -> MethodQuantInfo:
        block = tuple(block_size)
        varying_axes = [
            axis
            for axis, (dim, size) in enumerate(zip(shape, block, strict=True))
            if size != dim
        ]
        if not varying_axes:
            return replace(
                self, granularity="per_tensor", block_size=block, group_size=None
            )
        if len(varying_axes) == 1 and block[varying_axes[0]] == 1:
            return replace(
                self, granularity="per_channel", block_size=block, group_size=0
            )
        spans = [size for size in block if size != 1]
        if len(spans) <= 1:
            return replace(
                self,
                granularity="per_group",
                block_size=block,
                group_size=spans[0] if spans else 1,
            )
        return replace(self, granularity="per_block", block_size=block, group_size=None)


TestStep = (
    tuple[Tensor, ...] | Callable[[tuple[Tensor, ...], list[Any]], tuple[Tensor, ...]]
)


@dataclass(frozen=True)
class PreparedMethod:
    module: nn.Module
    example_inputs: tuple[Tensor, ...]
    dynamic_shapes: Any
    io_contract: dict[str, Any]
    follow_up_calls: tuple[TestStep, ...] = ()
    portable: bool = False

    @property
    def is_dynamic(self) -> bool:
        return any(
            leaf is not None and not isinstance(leaf, int) and leaf != Dim.STATIC
            for leaf in tree_leaves(self.dynamic_shapes)
        )


@dataclass(frozen=True)
class AudioExportBundle:
    name: str
    target: TargetProfile
    methods: dict[str, PreparedMethod]
    metadata: dict[str, Any]
    strict: bool = False
    constant_tensors: dict[str, Tensor] = field(default_factory=dict)
    precision_types: tuple[type[nn.Module], ...] = ()
    assets: tuple[Asset, ...] = ()
    manifest_extra: dict[str, Any] = field(default_factory=dict)
    skip_dim_order: bool = False
    default_linear_filter: Callable[[str, str], bool] | None = None

    @property
    def modules(self) -> dict[str, nn.Module]:
        return {name: method.module for name, method in self.methods.items()}

    @property
    def shared_state(self) -> set[Tensor]:
        seen = set()
        shared = set()
        for method in self.methods.values():
            for name, buffer in method.module.named_buffers():
                key = (name, id(buffer))
                if key in seen:
                    shared.add(buffer)
                seen.add(key)
        return shared


Model = TypeVar("Model", bound=nn.Module)
Options = TypeVar("Options")


class AudioAdapter(ABC, Generic[Model, Options]):
    def __init__(self, hub_files: Mapping[str, HubFile] | None = None) -> None:
        self.hub_files = hub_files or {}

    @abstractmethod
    def load(self, checkpoint: Path, options: Options) -> Model: ...

    @abstractmethod
    def prepare(
        self, model: Model, target: TargetProfile, options: Options
    ) -> AudioExportBundle:
        """Own mutable export state. Shared eager parameters must stay read-only."""
