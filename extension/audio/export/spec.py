# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Set
from dataclasses import dataclass, fields
from fnmatch import fnmatchcase
from importlib import import_module
from pathlib import Path
from typing import Callable


def tensor_spec(name: str, shape: list[int | str], dtype: str = "float32") -> dict:
    return {"name": name, "shape": shape, "dtype": dtype}


@dataclass(frozen=True)
class Asset:
    filename: str
    source: str | Path | None = None
    role: str | None = None
    optional: bool = False
    content: bytes | None = None
    validate: Callable[[Path], object] | None = None

    @property
    def source_path(self) -> Path:
        return Path(self.source or self.filename)

    def resolve(self, directory: Path | None) -> bytes | Path | None:
        """Return embedded bytes, a local file, or None for an absent optional file."""
        if self.content is not None:
            return self.content
        path = self.source_path
        if not path.is_absolute():
            if directory is None:
                raise ValueError(f"Supply assets_dir for {path}")
            path = directory / path
        if self.optional and not path.exists():
            return None
        if not path.is_file():
            raise FileNotFoundError(path)
        return path


@dataclass(frozen=True)
class ModelOptions(ABC):
    @property
    def needs_weights(self) -> bool:
        return True

    def validate(self, backend: str) -> None:  # noqa: B027
        pass

    @staticmethod
    @abstractmethod
    def add_arguments(parser) -> None: ...


@dataclass(frozen=True)
class ModelSpec:
    name: str
    adapter_module: str
    options_type: type[ModelOptions]
    detect: Callable[[dict, Set[str]], bool]
    backends: tuple[str, ...]
    checkpoint_files: tuple[str, ...]
    weights: tuple[tuple[str, ...], ...]
    assets: Callable[[str], tuple[Asset, ...]]
    repo_id: str | None = None
    revision: str | None = None

    def adapter(self):
        module = import_module(self.adapter_module, __package__)
        return module.Adapter()

    def download_patterns(
        self, filenames: Set[str], runtime: str, *, weights: bool
    ) -> set[str]:
        patterns = set(self.checkpoint_files)
        patterns.update(
            str(a.source_path) for a in self.assets(runtime) if a.content is None
        )
        if weights:
            for layout in self.weights:
                if any(
                    fnmatchcase(name, pattern)
                    for pattern in layout
                    for name in filenames
                ):
                    patterns.update(layout)
                    break
        return patterns

    def options(self, values: ModelOptions | dict) -> ModelOptions:
        if isinstance(values, self.options_type):
            return values
        if not isinstance(values, dict):
            raise ValueError(f"Expected {self.options_type.__name__} for {self.name}")
        unknown = values.keys() - {f.name for f in fields(self.options_type)}
        if unknown:
            flags = ", ".join("--" + k.replace("_", "-") for k in sorted(unknown))
            raise ValueError(f"{self.name} does not accept {flags}")
        return self.options_type(**values)
