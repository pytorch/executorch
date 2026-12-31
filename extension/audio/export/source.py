# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import hf_hub_download, HfApi, ModelInfo, snapshot_download
from huggingface_hub.constants import HF_HUB_OFFLINE

from .spec import HubFile, ModelOptions, ModelSpec


@dataclass(frozen=True)
class Checkpoint:
    directory: Path
    spec: ModelSpec
    revision: str | None = None
    hub_files: Mapping[str, HubFile] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckpointSource:
    spec: ModelSpec
    directory: Path | None
    repo_id: str | None = None
    revision: str | None = None
    filenames: frozenset[str] = frozenset()
    hub_files: Mapping[str, HubFile] = field(default_factory=dict)

    def resolve(
        self,
        options: ModelOptions,
        *,
        runtime: str,
        metadata_only: bool = False,
    ) -> Checkpoint:
        spec = self.spec.for_options(options)
        if self.repo_id is None:
            assert self.directory is not None
            return Checkpoint(self.directory, spec, self.revision)
        if metadata_only and self.directory is not None:
            return Checkpoint(self.directory, spec, self.revision)
        patterns = {"config.json"}
        if not metadata_only:
            patterns.update(
                spec.download_patterns(
                    self.filenames,
                    runtime,
                    weights=options.needs_weights,
                )
            )
        directory = snapshot_download(
            self.repo_id, revision=self.revision, allow_patterns=sorted(patterns)
        )
        return Checkpoint(Path(directory), spec, self.revision, self.hub_files)


def hub_files(repo_id: str, info: ModelInfo) -> dict[str, HubFile]:
    return {
        f.rfilename: HubFile(repo_id, info.sha, f.rfilename, f.lfs.size, f.lfs.sha256)
        for f in info.siblings
        if f.lfs is not None
    }


def _select(
    available: tuple[ModelSpec, ...],
    family: str | None,
    path: Path | None,
    filenames: Set[str],
    source: str | Path,
) -> ModelSpec:
    config = json.loads(path.read_text()) if path is not None and path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    matches = [s for s in available if s.detect(config, filenames)]
    if family is not None:
        spec = next((s for s in available if s.name == family), None)
        if spec is None:
            raise ValueError(f"Unsupported audio family {family!r}")
        if matches and spec not in matches:
            raise ValueError(f"--family {family} conflicts with {source}")
        if not matches and config.get("model_type"):
            raise ValueError(f"Unsupported audio model_type {config['model_type']!r}")
        return spec
    if len(matches) != 1:
        raise ValueError(
            f"Cannot identify a single audio model in {source}; specify --family"
        )
    return matches[0]


def inspect_checkpoint(
    source: str | Path,
    available: tuple[ModelSpec, ...],
    *,
    family: str | None = None,
    revision: str | None = None,
) -> CheckpointSource:
    directory = Path(source)
    local = directory.is_dir()
    if not local and (
        isinstance(source, Path)
        or directory.is_absolute()
        or str(source).startswith(".")
        or directory.is_file()
    ):
        raise ValueError(f"Expected a checkpoint directory at {source}")
    if family is not None and family not in {s.name for s in available}:
        raise ValueError(f"Unsupported audio family {family!r}")
    official = next((s for s in available if s.repo_id == source), None)
    if official is not None:
        if family and family != official.name:
            raise ValueError(f"--family {family} conflicts with {source}")
        family, revision = official.name, revision or official.revision
    if local or HF_HUB_OFFLINE:
        if not local:
            directory = Path(
                snapshot_download(str(source), revision=revision, local_files_only=True)
            )
            revision = directory.name
        files = {
            (Path(root) / name).relative_to(directory).as_posix()
            for root, _, names in os.walk(directory)
            for name in names
        }
        spec = _select(available, family, directory / "config.json", files, source)
        return CheckpointSource(spec, directory, revision=revision)
    repo_id = str(source)
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    if info.sha is None or info.siblings is None:
        raise ValueError(f"Missing snapshot revision or file listing for {source}")
    files = frozenset(f.rfilename for f in info.siblings)
    config = (
        Path(hf_hub_download(repo_id, "config.json", revision=info.sha))
        if "config.json" in files
        else None
    )
    spec = _select(available, family, config, files, source)
    return CheckpointSource(
        spec,
        config.parent if config is not None else None,
        repo_id,
        info.sha,
        files,
        hub_files(repo_id, info),
    )
