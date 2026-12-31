# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import hashlib
import json
import re

from abc import ABC, abstractmethod
from collections.abc import Mapping, Set
from dataclasses import dataclass, fields
from fnmatch import fnmatchcase
from importlib import import_module
from pathlib import Path
from types import MappingProxyType
from typing import Callable


def tensor_spec(name: str, shape: list[int | str], dtype: str = "float32") -> dict:
    return {"name": name, "shape": shape, "dtype": dtype}


@dataclass(frozen=True)
class HubFile:
    repo: str
    revision: str
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Asset:
    filename: str
    source: str | Path | None = None
    role: str | None = None
    optional: bool = False
    # download_patterns skips this, so list any checkpoint file it reads in
    # ModelSpec.checkpoint_files.
    content: bytes | Callable[[Path | None], bytes] | None = None
    validate: Callable[[Path], object] | None = None

    @property
    def source_path(self) -> Path:
        return Path(self.source or self.filename)

    def resolve(self, directory: Path | None) -> bytes | Path | None:
        if callable(self.content):
            return self.content(directory)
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


def voice_catalog_asset(
    languages: tuple[str, ...],
    packaged: Mapping[str, Asset],
    downloads: Mapping[str, HubFile] = MappingProxyType({}),
) -> Asset:
    """List packaged and downloadable voices in voices.json, the default first."""
    voices = tuple(dict.fromkeys((*packaged, *downloads)))
    if not packaged or any(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", voice) is None
        for voice in voices
    ):
        raise ValueError("Voice catalogs require voice names safe for asset filenames")
    if len(set(languages)) != len(languages) or any(
        len(language) > 63
        or re.fullmatch(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*", language) is None
        for language in languages
    ):
        raise ValueError("Voice catalog languages must be distinct BCP 47 tags")

    def entry(name: str, directory: Path | None) -> dict:
        if (file := downloads.get(name)) is not None:
            return {
                "name": name,
                "file": f"voice-{name}{Path(file.path).suffix}",
                "size": file.size,
                "sha256": file.sha256,
                "source": {
                    "repo": file.repo,
                    "revision": file.revision,
                    "path": file.path,
                },
            }
        data = packaged[name].resolve(directory)
        data = data.read_bytes() if isinstance(data, Path) else data
        return {
            "name": name,
            "file": packaged[name].filename,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    def content(directory: Path | None) -> bytes:
        entries = [entry(name, directory) for name in voices]
        catalog = {"languages": languages, "voices": entries}
        return (json.dumps(catalog, indent=2) + "\n").encode("utf-8")

    return Asset("voices.json", role="voice_catalog", content=content)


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
    variant: Callable[[ModelOptions], ModelSpec] | None = None

    def for_options(self, options: ModelOptions) -> ModelSpec:
        return self.variant(options) if self.variant else self

    def adapter(self, hub_files: Mapping[str, HubFile] | None = None):
        module = import_module(self.adapter_module, __package__)
        return module.Adapter(hub_files)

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
