# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import filecmp
import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from executorch.exir.native import NativeProgramManager, SampleSet, write_samples
from executorch.export import ExportSession, StageType

from .spec import Asset
from .verification import write_bundled_test_vectors


@dataclass(frozen=True)
class LoweredAudio:
    """A compiled program and the package description produced by the same lowering."""

    program: ExportSession | NativeProgramManager
    name: str
    description: dict
    assets: tuple[Asset, ...]
    assets_dir: Path | None
    test_vectors: dict[str, SampleSet]
    annotations: dict | None


def delegation_summary(session: ExportSession) -> dict:
    # The final stage inherits the lowering context even when the recipe releases intermediate graphs.
    infos = session.get_stage_artifacts()[StageType.TO_EXECUTORCH].get_context(
        "delegation_info_by_method", {}
    )
    return {
        name: {
            "delegates": info.num_delegated_subgraphs,
            "delegated_nodes": info.num_delegated_nodes,
            "non_delegated_ops": sorted(
                op
                for op, data in info.delegation_by_operator.items()
                if data.non_delegated
                and op not in ("getitem", "sym_size", "_local_scalar_dense")
            ),
        }
        for name, info in infos.items()
    }


def _write_assets(
    assets: tuple[Asset, ...], stage: Path, checkpoint: Path | None
) -> dict[str, str]:
    files = {}
    for asset in assets:
        output = stage / asset.filename
        if output.parent != stage or output.exists():
            raise ValueError(f"Invalid or duplicate asset filename: {asset.filename!r}")
        if asset.content is None:
            src = Path(asset.source or asset.filename)
            if not src.is_absolute() and checkpoint is None:
                raise ValueError(f"Supply a checkpoint directory for {src}")
            src = checkpoint / src if checkpoint is not None else src
            if asset.optional and not src.exists():
                continue
            copyfile(src, output)
        else:
            output.write_bytes(asset.content)
        if asset.validate is not None:
            asset.validate(output)
        if asset.role:
            files[asset.role] = asset.filename
    return files


def _write_tensor_data(program, stage: Path) -> str | list[str] | None:
    if not program._tensor_data:
        return None
    names = sorted(
        key if key.endswith(".ptd") else key + ".ptd" for key in program._tensor_data
    )
    if len(set(names)) != len(names) or any(
        Path(name).name != name or (stage / name).exists() for name in names
    ):
        raise ValueError(f"Invalid or duplicate tensor data filename in {names}")
    program.write_tensor_data_to_file(str(stage))
    return names[0] if len(names) == 1 else names


def publish(
    result: LoweredAudio,
    *,
    out_dir: Path,
    overwrite: bool = False,
) -> Path:
    """Publish the program with the package description captured during lowering."""
    if not result.name or result.name != Path(result.name).name:
        raise ValueError(f"Invalid audio model name: {result.name!r}")
    artifact = result.program
    dest = Path(out_dir)
    if dest.exists() and not dest.is_dir():
        raise ValueError(f"Expected an output directory at {dest}")
    parent = dest if dest.is_dir() else dest.parent
    parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=parent.resolve()) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        files = _write_assets(result.assets, stage, result.assets_dir)
        if isinstance(artifact, NativeProgramManager):
            package = stage / f"{result.name}.ptn"
            artifact.save(str(package), annotations=result.annotations)
            for name, sample_set in result.test_vectors.items():
                write_samples(str(package), name, sample_set)
        else:
            package = stage / f"{result.name}.pte"
            program = artifact.get_executorch_program_manager()
            with package.open("wb") as output:
                program.write_to_file(output)
            data = _write_tensor_data(program, stage)
            manifest = {
                **result.description,
                "files": {
                    **result.description.get("files", {}),
                    "program": package.name,
                    **files,
                    "data": data,
                },
            }
            if result.test_vectors:
                vectors_file = package.with_suffix(".bpte")
                if vectors_file.exists():
                    raise ValueError(
                        f"Duplicate test vector filename: {vectors_file.name}"
                    )
                manifest["test_vectors"] = write_bundled_test_vectors(
                    package, vectors_file, result.test_vectors
                )
                manifest["files"]["test_vectors"] = vectors_file.name
            package.with_suffix(".json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
        return publish_directory(package, dest, overwrite=overwrite)


def _same_asset(src: Path, dst: Path, manifest: Path) -> bool:
    if not dst.is_file():
        return False
    if filecmp.cmp(src, dst, shallow=False):
        return True
    if src != manifest:
        return False
    try:
        return json.dumps(json.loads(src.read_bytes()), sort_keys=True) == json.dumps(
            json.loads(dst.read_bytes()), sort_keys=True
        )
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False


def publish_directory(
    package: Path, destination: Path, *, overwrite: bool = False
) -> Path:
    stage = package.parent
    published = destination / package.name
    if not destination.exists():
        stage.replace(destination)
        return published
    existing = {
        p.name
        for p in destination.resolve().iterdir()
        if p != stage and not stage.is_relative_to(p)
    }
    staged = {p.name for p in stage.iterdir()}
    if existing:
        extra = existing ^ staged
        if extra or package.name not in existing:
            raise ValueError(
                f"{destination} has a different file set {sorted(extra or existing)}; choose a new output directory"
            )
        if not overwrite:
            for src in stage.iterdir():
                if src != package and not _same_asset(
                    src, destination / src.name, package.with_suffix(".json")
                ):
                    raise ValueError(
                        f"{destination / src.name} differs; use --overwrite or a new directory"
                    )
            package.replace(published)
            return published
    with TemporaryDirectory(dir=stage.parent) as temp, ExitStack() as rollback:
        for src in [p for p in stage.iterdir() if p != package] + [package]:
            dst = destination / src.name
            if dst.exists():
                backup = Path(temp) / src.name
                dst.replace(backup)
                rollback.callback(backup.replace, dst)
            src.replace(dst)
            rollback.callback(dst.replace, src)
        rollback.pop_all()
    return published
