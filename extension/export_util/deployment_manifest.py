# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Optional deployment metadata for a PTE and its external tensor files."""

import hashlib
import json
import re
import tempfile
from pathlib import Path, PureWindowsPath
from typing import Any, Optional, Sequence

from executorch.exir import ExecutorchProgramManager
from executorch.exir.schema import KernelTypes, Tensor
from executorch.extension.export_util.utils import save_pte_program

_SCHEMA_VERSION = 1


def _artifact(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"name": path.name, "size_bytes": size, "sha256": digest.hexdigest()}


def _value_metadata(value: KernelTypes) -> dict[str, Any]:
    result: dict[str, Any] = {"kind": type(value).__name__}
    if isinstance(value, Tensor):
        result.update(
            dtype=value.scalar_type.name,
            sizes=list(value.sizes),
            dim_order=list(value.dim_order),
            shape_dynamism=value.shape_dynamism.name,
        )
    return result


def _artifact_paths(directory: Path, names: Sequence[str]) -> list[Path]:
    paths = []
    seen = set()
    for name in names:
        if (
            not isinstance(name, str)
            or "\x00" in name
            or Path(name).name != name
            or PureWindowsPath(name).name != name
            or Path(name).suffix not in (".pte", ".ptd")
            or name in seen
        ):
            raise ValueError(f"Invalid or duplicate artifact name: {name!r}")
        seen.add(name)
        path = directory / name
        if path.is_symlink():
            raise ValueError(f"Artifact must not be a symbolic link: {name}")
        paths.append(path)
    if sum(path.suffix == ".pte" for path in paths) != 1:
        raise ValueError("Expected exactly one PTE artifact")
    return paths


def build_deployment_manifest(
    program_manager: ExecutorchProgramManager,
    pte_path: str | Path,
    tensor_files: Optional[Sequence[str | Path]] = None,
) -> dict[str, Any]:
    """Describe an export already saved in one directory.

    The manager supplies the required PTD names. If given, tensor_files must
    match those files exactly. Unrelated files in the directory are ignored.
    """
    pte = Path(pte_path)
    paths = _artifact_paths(
        pte.parent, [pte.name, *sorted(program_manager.tensor_data_filenames)]
    )
    if tensor_files is not None and sorted(
        Path(path).absolute() for path in tensor_files
    ) != sorted(path.absolute() for path in paths[1:]):
        raise ValueError("Tensor files do not match the exported program")

    program = program_manager.executorch_program
    methods = []
    for plan in sorted(program.execution_plan, key=lambda plan: plan.name):
        methods.append(
            {
                "name": plan.name,
                "inputs": [_value_metadata(plan.values[i].val) for i in plan.inputs],
                "outputs": [_value_metadata(plan.values[i].val) for i in plan.outputs],
                "delegates": sorted({delegate.id for delegate in plan.delegates}),
            }
        )
    return {
        "schema_version": _SCHEMA_VERSION,
        "program_version": program.version,
        "methods": methods,
        "artifacts": [_artifact(path) for path in paths],
    }


def save_pte_with_manifest(
    program_manager: ExecutorchProgramManager, pte_path: str | Path
) -> Path:
    """Write a .pte, its .ptd files and a sibling .manifest.json. Return the JSON path."""
    pte = Path(pte_path)
    # Reject ambiguous or out-of-directory tensor names before opening any files.
    _artifact_paths(pte.parent, [pte.name, *program_manager.tensor_data_filenames])
    save_pte_program(program_manager, str(pte), str(pte.parent))
    manifest = build_deployment_manifest(program_manager, pte)
    destination = pte.with_suffix(".manifest.json")
    # Publish the JSON only once all artifacts have been written and hashed.
    with tempfile.TemporaryDirectory(dir=pte.parent) as directory:
        temporary = Path(directory) / destination.name
        temporary.write_bytes(
            (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
        )
        temporary.replace(destination)
    return destination


def verify_deployment_manifest(
    manifest: dict[str, Any], directory: str | Path
) -> list[str]:
    """Return missing or changed filenames. Invalid artifact records raise ValueError."""
    if manifest.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("Expected an artifact list")
    for record in artifacts:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("name"), str)
            or type(record.get("size_bytes")) is not int
            or record["size_bytes"] < 0
            or not isinstance(record.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", record["sha256"])
        ):
            raise ValueError("Invalid artifact record")

    paths = _artifact_paths(Path(directory), [entry["name"] for entry in artifacts])
    failures = []
    for path, expected in zip(paths, artifacts):
        try:
            if not path.is_file() or _artifact(path) != expected:
                failures.append(path.name)
        except FileNotFoundError:
            failures.append(path.name)
    return failures
