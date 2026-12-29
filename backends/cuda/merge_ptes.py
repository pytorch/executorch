# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import copy
import hashlib
import logging
import os
import shutil
import struct
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from executorch.backends.cuda.cuda_weight_collector import (
    CudaAotiMetadata,
    CudaAotiVariant,
    CudaWeightEntry,
    decode_cuda_aoti_metadata,
    encode_cuda_aoti_metadata,
)
from executorch.backends.cuda.passes.lower_offgraph_kv import OFFGRAPH_KV_FQN_PREFIX
from executorch.backends.cuda.utils.glibc_version import (
    format_glibc_version,
    GlibcVersion,
    MIN_GLIBC_VERSION_COMPILE_SPEC,
    parse_glibc_version,
    required_glibc_version,
)
from executorch.exir._serialize._cord import Cord
from executorch.exir._serialize._named_data_store import (
    NamedDataStore,
    NamedDataStoreOutput,
)
from executorch.exir._serialize._program import (
    deserialize_pte_binary,
    PTEFile,
    serialize_pte_binary,
)
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.schema import (
    BackendDelegateDataReference,
    BackendDelegateInlineData,
    DataLocation,
    Program,
)
from executorch.extension.flat_tensor.serialize.serialize import (
    _deserialize_to_flat_tensor,
    FlatTensorHeader,
)


CUDA_BACKEND_ID = "CudaBackend"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CudaPteInput:
    """One CUDA PTE input and its optional external tensor data."""

    pte_path: Path
    ptd_path: Optional[Path]


@dataclass(frozen=True)
class CudaPteProvenance:
    delegate: Tuple[str, int]
    kind: str
    target_sm: int
    ptx_compute: int
    source_pte: Path
    glibc_version: Optional[GlibcVersion] = None


@dataclass(frozen=True)
class CudaPteMergeResult:
    pte: Cord
    provenance: Tuple[CudaPteProvenance, ...]


@dataclass(frozen=True)
class _PtdBlob:
    offset: int
    size: int


class _PtdIndex:
    def __init__(self, path: Path) -> None:
        self.path = path
        with path.open("rb") as source:
            prefix = source.read(8 + FlatTensorHeader.EXPECTED_LENGTH)
            header = FlatTensorHeader.from_bytes(prefix[8:])
            if not header.is_valid():
                raise ValueError(f"Invalid PTD header in {path}")
            source.seek(0)
            flatbuffer_size = header.flatbuffer_offset + header.flatbuffer_size
            flat_tensor = _deserialize_to_flat_tensor(source.read(flatbuffer_size))

        file_size = path.stat().st_size
        self._blobs: Dict[str, _PtdBlob] = {}
        for named_data in flat_tensor.named_data:
            if named_data.key in self._blobs:
                raise ValueError(f"PTD contains duplicate key {named_data.key!r}")
            if named_data.segment_index >= len(flat_tensor.segments):
                raise ValueError(
                    f"PTD key {named_data.key!r} has an invalid segment index"
                )
            segment = flat_tensor.segments[named_data.segment_index]
            offset = header.segment_base_offset + segment.offset
            if offset + segment.size > file_size:
                raise ValueError(f"PTD key {named_data.key!r} extends past end of file")
            self._blobs[named_data.key] = _PtdBlob(offset, segment.size)
        self._digests: Dict[str, bytes] = {}

    def keys(self) -> set[str]:
        return set(self._blobs)

    def size(self, key: str) -> int:
        try:
            return self._blobs[key].size
        except KeyError as error:
            raise ValueError(f"PTD {self.path} does not contain key {key!r}") from error

    def sha256(self, key: str) -> bytes:
        digest = self._digests.get(key)
        if digest is not None:
            return digest
        try:
            blob = self._blobs[key]
        except KeyError as error:
            raise ValueError(f"PTD {self.path} does not contain key {key!r}") from error

        hasher = hashlib.sha256()
        remaining = blob.size
        with self.path.open("rb") as source:
            source.seek(blob.offset)
            while remaining:
                chunk = source.read(min(8 * 1024 * 1024, remaining))
                if not chunk:
                    raise ValueError(f"PTD {self.path} is truncated at key {key!r}")
                hasher.update(chunk)
                remaining -= len(chunk)
        digest = hasher.digest()
        self._digests[key] = digest
        return digest


@dataclass
class _CudaDelegate:
    identity: Tuple[str, int]
    metadata: CudaAotiMetadata


@dataclass
class _Artifact:
    source: CudaPteInput
    pte: PTEFile
    pte_named_data: Dict[str, bytes]
    ptd: Optional[_PtdIndex]
    delegates: List[_CudaDelegate]

    def blob_size(self, key: str) -> int:
        data = self.pte_named_data.get(key)
        if data is not None:
            return len(data)
        if self.ptd is not None:
            return self.ptd.size(key)
        raise ValueError(f"{self.source.pte_path} does not contain named data {key!r}")

    def blob_sha256(self, key: str) -> bytes:
        data = self.pte_named_data.get(key)
        if data is not None:
            return hashlib.sha256(data).digest()
        if self.ptd is not None:
            return self.ptd.sha256(key)
        raise ValueError(f"{self.source.pte_path} does not contain named data {key!r}")


def _named_data_bytes(output: Optional[NamedDataStoreOutput]) -> Dict[str, bytes]:
    if output is None:
        return {}
    return {
        key: bytes(output.buffers[entry.buffer_index])
        for key, entry in output.pte_data.items()
    }


def _delegate_payload(program: Program, delegate) -> bytes:
    if delegate.processed.location != DataLocation.INLINE:
        raise ValueError("PTE deserialization did not restore delegate data inline")
    try:
        return bytes(program.backend_delegate_data[delegate.processed.index].data)
    except IndexError as error:
        raise ValueError("CUDA delegate references invalid processed data") from error


def _load_artifact(source: CudaPteInput) -> _Artifact:
    pte = deserialize_pte_binary(source.pte_path.read_bytes())
    delegates = []
    for plan in pte.program.execution_plan:
        for delegate_index, delegate in enumerate(plan.delegates):
            if delegate.id != CUDA_BACKEND_ID:
                continue
            metadata = decode_cuda_aoti_metadata(
                _delegate_payload(pte.program, delegate)
            )
            if metadata.variants[0].target_sm == 0:
                raise ValueError(
                    f"Untargeted CUDA metadata in {source.pte_path} cannot be merged"
                )
            delegates.append(_CudaDelegate((plan.name, delegate_index), metadata))
    if not delegates:
        raise ValueError(f"{source.pte_path} contains no CUDA delegates")
    ptd = _PtdIndex(source.ptd_path) if source.ptd_path is not None else None
    return _Artifact(source, pte, _named_data_bytes(pte.named_data), ptd, delegates)


# Compile specs that only shape how a variant was exported, so variants that
# differ in them still merge. The Helion swaps' modes (helion/helion_attention_swap.py,
# helion/q4_zpf16_a8_swap.py) select the kernels a variant compiles for its GPU:
# a method can run Helion's kernels on one GPU and the default ones on another
# (Muse Glimmer's export_solo --helion-capability).
_EXPORT_ONLY_SPEC_KEYS = (
    "cuda_include_ptx",
    "data_name",
    "helion_attention_mode",
    "helion_attention_strict",
    "helion_q4_zpf16_a8_kernel_mode",
    MIN_GLIBC_VERSION_COMPILE_SPEC,
)


def _normalized_program(program: Program) -> Program:
    normalized = copy.deepcopy(program)
    payloads = []
    for plan in normalized.execution_plan:
        for delegate in plan.delegates:
            payload = _delegate_payload(normalized, delegate)
            if delegate.id == CUDA_BACKEND_ID:
                payload = b"CUDA_AOTI_VARIANTS"
                delegate.compile_specs = [
                    spec
                    for spec in delegate.compile_specs
                    if spec.key not in _EXPORT_ONLY_SPEC_KEYS
                ]
            delegate.processed = BackendDelegateDataReference(
                location=DataLocation.INLINE, index=len(payloads)
            )
            payloads.append(BackendDelegateInlineData(data=payload))
    normalized.backend_delegate_data = payloads
    return normalized


def _entry_map(entries: Iterable[CudaWeightEntry]) -> Dict[str, CudaWeightEntry]:
    result = {}
    for entry in entries:
        if entry.fqn in result:
            raise ValueError(f"Duplicate CUDA weight FQN {entry.fqn!r}")
        result[entry.fqn] = entry
    return result


def _entry_without_storage_key(entry: CudaWeightEntry) -> Tuple[object, ...]:
    return (
        entry.fqn,
        entry.storage_nbytes,
        entry.dtype,
        entry.device_type,
        entry.storage_offset,
        entry.sizes,
        entry.strides,
    )


def _validate_shared_weights(
    reference: _Artifact,
    reference_metadata: CudaAotiMetadata,
    candidate: _Artifact,
    candidate_metadata: CudaAotiMetadata,
    identity: Tuple[str, int],
) -> None:
    reference_entries = _entry_map(reference_metadata.entries)
    candidate_entries = _entry_map(candidate_metadata.entries)
    if reference_entries.keys() != candidate_entries.keys():
        raise ValueError(f"CUDA weights differ for delegate {identity}: FQN mismatch")

    for fqn, reference_entry in reference_entries.items():
        candidate_entry = candidate_entries[fqn]
        if _entry_without_storage_key(reference_entry) != _entry_without_storage_key(
            candidate_entry
        ):
            raise ValueError(
                f"CUDA weight metadata differs for delegate {identity}, FQN {fqn!r}"
            )
        if fqn.startswith(OFFGRAPH_KV_FQN_PREFIX):
            # The runtime binds off-graph KV tensors to its KV pool; the export
            # stores no data for them.
            continue
        if (
            reference.blob_size(reference_entry.storage_key)
            != reference_entry.storage_nbytes
        ):
            raise ValueError(
                f"CUDA weight {fqn!r} has an invalid size in {reference.source.pte_path}"
            )
        if (
            candidate.blob_size(candidate_entry.storage_key)
            != candidate_entry.storage_nbytes
        ):
            raise ValueError(
                f"CUDA weight {fqn!r} has an invalid size in {candidate.source.pte_path}"
            )
        if reference.blob_sha256(reference_entry.storage_key) != candidate.blob_sha256(
            candidate_entry.storage_key
        ):
            raise ValueError(
                f"CUDA weight content differs for delegate {identity}, FQN {fqn!r}"
            )


def _cuda_so_keys(artifact: _Artifact) -> set[str]:
    return {
        variant.so_blob_key
        for delegate in artifact.delegates
        for variant in delegate.metadata.variants
    }


def _cuda_weight_keys(artifact: _Artifact) -> set[str]:
    return {
        entry.storage_key
        for delegate in artifact.delegates
        for entry in delegate.metadata.entries
    }


def _validate_programs(reference: _Artifact, candidate: _Artifact) -> None:
    if _normalized_program(reference.pte.program) != _normalized_program(
        candidate.pte.program
    ):
        raise ValueError(
            f"ExecuTorch programs differ between {reference.source.pte_path} and "
            f"{candidate.source.pte_path}"
        )
    if reference.pte.mutable_data != candidate.pte.mutable_data:
        raise ValueError(
            f"Mutable program data differs between {reference.source.pte_path} and "
            f"{candidate.source.pte_path}"
        )

    reference_non_cuda = {
        key: value
        for key, value in reference.pte_named_data.items()
        if key not in _cuda_so_keys(reference)
        and key not in _cuda_weight_keys(reference)
    }
    candidate_non_cuda = {
        key: value
        for key, value in candidate.pte_named_data.items()
        if key not in _cuda_so_keys(candidate)
        and key not in _cuda_weight_keys(candidate)
    }
    if reference_non_cuda != candidate_non_cuda:
        raise ValueError(
            f"Non-CUDA named data differs between {reference.source.pte_path} and "
            f"{candidate.source.pte_path}"
        )

    reference_external = (
        reference.ptd.keys() - _cuda_weight_keys(reference)
        if reference.ptd is not None
        else set()
    )
    candidate_external = (
        candidate.ptd.keys() - _cuda_weight_keys(candidate)
        if candidate.ptd is not None
        else set()
    )
    if reference_external != candidate_external:
        raise ValueError(
            f"Non-CUDA external data differs between {reference.source.pte_path} and "
            f"{candidate.source.pte_path}"
        )
    for key in reference_external:
        if reference.blob_size(key) != candidate.blob_size(
            key
        ) or reference.blob_sha256(key) != candidate.blob_sha256(key):
            raise ValueError(
                f"External data {key!r} differs between "
                f"{reference.source.pte_path} and {candidate.source.pte_path}"
            )


def _compact_delegate_data(program: Program) -> None:
    payloads = []
    for plan in program.execution_plan:
        for delegate in plan.delegates:
            payload = _delegate_payload(program, delegate)
            delegate.processed = BackendDelegateDataReference(
                location=DataLocation.INLINE, index=len(payloads)
            )
            payloads.append(BackendDelegateInlineData(data=payload))
    program.backend_delegate_data = payloads


def _select_merge_fallback(
    inherited_fallbacks: Sequence[Tuple[_Artifact, CudaAotiVariant]],
    fallback_artifact: Optional[_Artifact],
    fallback_delegates: Optional[Dict[Tuple[str, int], CudaAotiMetadata]],
    reference: _Artifact,
    reference_metadata: CudaAotiMetadata,
    identity: Tuple[str, int],
) -> Optional[Tuple[_Artifact, CudaAotiVariant]]:
    if fallback_artifact is not None:
        assert fallback_delegates is not None
        metadata = fallback_delegates[identity]
        _validate_shared_weights(
            reference, reference_metadata, fallback_artifact, metadata, identity
        )
        if len(metadata.variants) != 1 or not metadata.variants[0].ptx_compute:
            raise ValueError(
                f"Fallback PTE {fallback_artifact.source.pte_path} must contain "
                f"exactly one PTX-capable variant for delegate {identity}"
            )
        return fallback_artifact, replace(metadata.variants[0], fallback_only=True)

    if not inherited_fallbacks:
        return None
    fallback_source, fallback = inherited_fallbacks[0]
    try:
        fallback_data = fallback_source.pte_named_data[fallback.so_blob_key]
    except KeyError as error:
        raise ValueError(
            f"{fallback_source.source.pte_path} does not contain CUDA SO "
            f"{fallback.so_blob_key!r}"
        ) from error
    for candidate_source, candidate in inherited_fallbacks[1:]:
        try:
            candidate_data = candidate_source.pte_named_data[candidate.so_blob_key]
        except KeyError as error:
            raise ValueError(
                f"{candidate_source.source.pte_path} does not contain CUDA SO "
                f"{candidate.so_blob_key!r}"
            ) from error
        if candidate != fallback or candidate_data != fallback_data:
            raise ValueError(
                f"CUDA fallback variants differ for delegate {identity} between "
                f"{fallback_source.source.pte_path} and "
                f"{candidate_source.source.pte_path}"
            )
    return fallback_source, fallback


def _library_glibc_version(
    artifact: _Artifact, so_blob_key: str, so_data: bytes
) -> Optional[GlibcVersion]:
    try:
        return required_glibc_version(so_data)
    except (IndexError, ValueError, struct.error) as error:
        raise ValueError(
            f"{artifact.source.pte_path} has a malformed CUDA SO {so_blob_key!r}"
        ) from error


def _merge_delegate_variants(
    regular_artifacts: Sequence[_Artifact],
    regular_delegates: Sequence[Dict[Tuple[str, int], CudaAotiMetadata]],
    fallback_artifact: Optional[_Artifact],
    fallback_delegates: Optional[Dict[Tuple[str, int], CudaAotiMetadata]],
    reference_metadata: CudaAotiMetadata,
    identity: Tuple[str, int],
    merged_store: NamedDataStore,
    provenance: List[CudaPteProvenance],
) -> List[CudaAotiVariant]:
    variants = []
    target_sms = set()
    inherited_fallbacks: List[Tuple[_Artifact, CudaAotiVariant]] = []
    reference = regular_artifacts[0]
    for artifact, delegates in zip(regular_artifacts, regular_delegates):
        metadata = delegates[identity]
        _validate_shared_weights(
            reference, reference_metadata, artifact, metadata, identity
        )
        for variant in metadata.variants:
            if variant.fallback_only:
                inherited_fallbacks.append((artifact, variant))
                continue
            if variant.target_sm in target_sms:
                raise ValueError(f"Duplicate CUDA target sm{variant.target_sm}")
            target_sms.add(variant.target_sm)
            try:
                so_data = artifact.pte_named_data[variant.so_blob_key]
            except KeyError as error:
                raise ValueError(
                    f"{artifact.source.pte_path} does not contain CUDA SO "
                    f"{variant.so_blob_key!r}"
                ) from error
            merged_store.add_named_data(variant.so_blob_key, so_data)
            variants.append(replace(variant, ptx_compute=0))
            provenance.append(
                CudaPteProvenance(
                    delegate=identity,
                    kind="cubin",
                    target_sm=variant.target_sm,
                    ptx_compute=0,
                    source_pte=artifact.source.pte_path,
                    glibc_version=_library_glibc_version(
                        artifact, variant.so_blob_key, so_data
                    ),
                )
            )

    variants.sort(key=lambda variant: variant.target_sm)
    fallback_selection = _select_merge_fallback(
        inherited_fallbacks,
        fallback_artifact,
        fallback_delegates,
        reference,
        reference_metadata,
        identity,
    )
    if fallback_selection is None:
        return variants
    fallback_source, fallback = fallback_selection

    try:
        so_data = fallback_source.pte_named_data[fallback.so_blob_key]
    except KeyError as error:
        raise ValueError(
            f"{fallback_source.source.pte_path} does not contain CUDA SO "
            f"{fallback.so_blob_key!r}"
        ) from error
    merged_store.add_named_data(fallback.so_blob_key, so_data)
    variants.append(fallback)
    provenance.append(
        CudaPteProvenance(
            delegate=identity,
            kind="ptx-fallback",
            target_sm=fallback.target_sm,
            ptx_compute=fallback.ptx_compute,
            source_pte=fallback_source.source.pte_path,
            glibc_version=_library_glibc_version(
                fallback_source, fallback.so_blob_key, so_data
            ),
        )
    )
    return variants


def _load_merge_artifacts(
    inputs: Sequence[CudaPteInput], fallback: Optional[CudaPteInput]
) -> Tuple[List[_Artifact], Optional[_Artifact], List[Tuple[str, int]]]:
    regular_artifacts = [_load_artifact(source) for source in inputs]
    fallback_artifact = _load_artifact(fallback) if fallback is not None else None
    artifacts = [*regular_artifacts]
    if fallback_artifact is not None:
        artifacts.append(fallback_artifact)

    reference = regular_artifacts[0]
    reference_identities = [delegate.identity for delegate in reference.delegates]
    for candidate in artifacts[1:]:
        _validate_programs(reference, candidate)
        candidate_identities = [delegate.identity for delegate in candidate.delegates]
        if candidate_identities != reference_identities:
            raise ValueError(
                f"CUDA delegate layout differs between {reference.source.pte_path} "
                f"and {candidate.source.pte_path}"
            )
    return regular_artifacts, fallback_artifact, reference_identities


def _inputs_min_glibc_version(
    artifacts: Iterable[_Artifact],
) -> Optional[GlibcVersion]:
    """The oldest glibc any input was exported to support."""
    versions = []
    for artifact in artifacts:
        specs = [
            spec
            for plan in artifact.pte.program.execution_plan
            for delegate in plan.delegates
            if delegate.id == CUDA_BACKEND_ID
            for spec in delegate.compile_specs
            if spec.key == MIN_GLIBC_VERSION_COMPILE_SPEC
        ]
        try:
            versions += [parse_glibc_version(spec.value.decode()) for spec in specs]
        except ValueError as error:
            raise ValueError(f"{artifact.source.pte_path}: {error}") from error
    return min(versions, default=None)


def _target_name(entry: CudaPteProvenance) -> str:
    if entry.kind == "cubin":
        return f"sm{entry.target_sm}"
    return f"compute_{entry.ptx_compute} (source sm{entry.target_sm})"


def _glibc_versions_by_target(
    provenance: Iterable[CudaPteProvenance],
) -> Dict[Tuple[str, Path], Optional[GlibcVersion]]:
    """The oldest glibc that can load every library of each target, or None if that
    is unknown for one."""
    versions: Dict[Tuple[str, Path], Optional[GlibcVersion]] = {}
    for entry in provenance:
        key = (_target_name(entry), entry.source_pte)
        version = entry.glibc_version
        if version is not None and key in versions:
            previous = versions[key]
            version = None if previous is None else max(previous, version)
        versions[key] = version
    return versions


def _check_glibc_versions(
    provenance: Iterable[CudaPteProvenance], min_glibc_version: GlibcVersion
) -> None:
    minimum = format_glibc_version(min_glibc_version)
    versions = _glibc_versions_by_target(provenance)
    unknown = [
        f"{target} ({source_pte})"
        for (target, source_pte), version in versions.items()
        if version is None
    ]
    if unknown:
        raise ValueError(
            f"Cannot check that the merged program supports glibc {minimum}: these "
            f"targets name no known glibc version: {'; '.join(unknown)}"
        )
    refused = [
        f"{target} needs glibc {format_glibc_version(version)} ({source_pte})"
        for (target, source_pte), version in versions.items()
        if version > min_glibc_version
    ]
    if refused:
        raise ValueError(
            f"The merged program must support glibc {minimum}, but "
            f"{'; '.join(refused)}. Export again with CXX set to a compiler whose "
            f"sysroot has glibc {minimum} or older, or merge with a newer "
            "--min-glibc-version."
        )


def _prepare_merged_output(
    reference: _Artifact, min_glibc_version: Optional[GlibcVersion]
) -> Tuple[Program, NamedDataStore]:
    merged_program = copy.deepcopy(reference.pte.program)
    for plan in merged_program.execution_plan:
        for delegate in plan.delegates:
            if delegate.id == CUDA_BACKEND_ID:
                delegate.compile_specs = [
                    spec
                    for spec in delegate.compile_specs
                    if spec.key not in _EXPORT_ONLY_SPEC_KEYS
                ]
                if min_glibc_version is not None:
                    # A later merge of this output must keep the promise too.
                    delegate.compile_specs.append(
                        CompileSpec(
                            MIN_GLIBC_VERSION_COMPILE_SPEC,
                            format_glibc_version(min_glibc_version).encode("utf-8"),
                        )
                    )

    merged_store = NamedDataStore()
    if reference.pte.named_data is not None:
        cuda_so_keys = _cuda_so_keys(reference)
        merged_store.merge_named_data_store(
            NamedDataStoreOutput(
                buffers=reference.pte.named_data.buffers,
                pte_data={
                    key: entry
                    for key, entry in reference.pte.named_data.pte_data.items()
                    if key not in cuda_so_keys
                },
                external_data={
                    filename: {
                        key: entry
                        for key, entry in entries.items()
                        if key not in cuda_so_keys
                    }
                    for filename, entries in reference.pte.named_data.external_data.items()
                },
            )
        )
    return merged_program, merged_store


def merge_cuda_pte_files_with_provenance(
    inputs: Sequence[CudaPteInput],
    fallback: Optional[CudaPteInput] = None,
    min_glibc_version: Optional[GlibcVersion] = None,
) -> CudaPteMergeResult:
    """Merge CUDA variants and an optional PTX-capable fallback source.

    Every library must load on ``min_glibc_version``, by default the oldest one
    that an input's compile spec of that name asks for."""
    if torch.version.hip is not None:
        raise RuntimeError(
            "CUDA PTE merging supports only NVIDIA CUDA and is not supported on ROCm"
        )
    if not inputs:
        raise ValueError("At least one regular CUDA PTE input is required")
    if len(inputs) + int(fallback is not None) < 2:
        raise ValueError("At least two CUDA PTE inputs are required")
    regular_artifacts, fallback_artifact, reference_identities = _load_merge_artifacts(
        inputs, fallback
    )
    reference = regular_artifacts[0]
    inputs_min_glibc_version = _inputs_min_glibc_version(
        regular_artifacts
        if fallback_artifact is None
        else [*regular_artifacts, fallback_artifact]
    )
    if min_glibc_version is None:
        min_glibc_version = inputs_min_glibc_version
    elif (
        inputs_min_glibc_version is not None
        and min_glibc_version > inputs_min_glibc_version
    ):
        logger.warning(
            "An input was exported to support glibc %s, but the merged program only "
            "has to support glibc %s",
            format_glibc_version(inputs_min_glibc_version),
            format_glibc_version(min_glibc_version),
        )
    merged_program, merged_store = _prepare_merged_output(reference, min_glibc_version)

    regular_delegates = [
        {delegate.identity: delegate.metadata for delegate in artifact.delegates}
        for artifact in regular_artifacts
    ]
    fallback_delegates = (
        {
            delegate.identity: delegate.metadata
            for delegate in fallback_artifact.delegates
        }
        if fallback_artifact is not None
        else None
    )
    expected_variants = None
    provenance: List[CudaPteProvenance] = []
    for identity_index, identity in enumerate(reference_identities):
        reference_metadata = reference.delegates[identity_index].metadata
        variants = _merge_delegate_variants(
            regular_artifacts,
            regular_delegates,
            fallback_artifact,
            fallback_delegates,
            reference_metadata,
            identity,
            merged_store,
            provenance,
        )
        current_variants = tuple(
            (variant.target_sm, variant.ptx_compute, variant.fallback_only)
            for variant in variants
        )
        if expected_variants is None:
            expected_variants = current_variants
        elif current_variants != expected_variants:
            raise ValueError(
                f"CUDA target variants differ across delegates at {identity}"
            )
        merged_payload = encode_cuda_aoti_metadata(variants, reference_metadata.entries)
        plan_name, delegate_index = identity
        plan = next(
            plan for plan in merged_program.execution_plan if plan.name == plan_name
        )
        delegate = plan.delegates[delegate_index]
        delegate.processed = BackendDelegateDataReference(
            location=DataLocation.INLINE,
            index=len(merged_program.backend_delegate_data),
        )
        merged_program.backend_delegate_data.append(
            BackendDelegateInlineData(data=merged_payload)
        )

    if min_glibc_version is not None:
        _check_glibc_versions(provenance, min_glibc_version)
    _compact_delegate_data(merged_program)
    return CudaPteMergeResult(
        pte=serialize_pte_binary(
            PTEFile(
                program=merged_program,
                mutable_data=reference.pte.mutable_data,
                named_data=merged_store.get_named_data_store_output(),
            ),
            extract_delegate_segments=True,
        ),
        provenance=tuple(provenance),
    )


def merge_cuda_pte_files(
    inputs: Sequence[CudaPteInput],
    fallback: Optional[CudaPteInput] = None,
    min_glibc_version: Optional[GlibcVersion] = None,
) -> Cord:
    return merge_cuda_pte_files_with_provenance(inputs, fallback, min_glibc_version).pte


def _glibc_version_argument(text: str) -> GlibcVersion:
    try:
        return parse_glibc_version(text)
    except ValueError as error:
        # argparse hides the message of any other error.
        raise argparse.ArgumentTypeError(str(error)) from error


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Merge CUDA PTE variants with an optional explicit PTX fallback")
    )
    parser.add_argument(
        "--input-pte",
        action="append",
        required=True,
        type=Path,
        help=(
            "CUDA PTE contributing native variants and, for a previous merge output, "
            "an inherited fallback; the first input supplies common data"
        ),
    )
    parser.add_argument(
        "--input-ptd",
        action="append",
        type=Path,
        default=[],
        help="PTD paired by position with --input-pte",
    )
    parser.add_argument(
        "--fallback-pte",
        type=Path,
        help=(
            "CUDA PTE containing exactly one PTX-capable variant to use as the "
            "runtime fallback"
        ),
    )
    parser.add_argument(
        "--fallback-ptd",
        type=Path,
        help="PTD paired with --fallback-pte",
    )
    parser.add_argument(
        "--min-glibc-version",
        type=_glibc_version_argument,
        help=(
            "Oldest glibc the output must support, for example 2.34; refuse to merge "
            "a library that needs a newer one. Defaults to the oldest "
            "min_glibc_version the inputs were exported with, if any"
        ),
    )
    parser.add_argument("--output-pte", required=True, type=Path)
    parser.add_argument("--output-ptd", type=Path)
    return parser.parse_args()


def main() -> None:
    """Command-line entry point for CUDA PTE merging."""
    args = _parse_args()
    if args.input_ptd and len(args.input_ptd) != len(args.input_pte):
        raise ValueError("--input-ptd must be provided once per --input-pte")
    if args.input_ptd and args.output_ptd is None:
        raise ValueError("--output-ptd is required when --input-ptd is provided")
    if args.fallback_ptd is not None and args.fallback_pte is None:
        raise ValueError("--fallback-ptd requires --fallback-pte")
    sources = [
        CudaPteInput(
            pte_path=pte_path,
            ptd_path=args.input_ptd[index] if args.input_ptd else None,
        )
        for index, pte_path in enumerate(args.input_pte)
    ]
    fallback = (
        CudaPteInput(
            pte_path=args.fallback_pte,
            ptd_path=args.fallback_ptd,
        )
        if args.fallback_pte is not None
        else None
    )
    result = merge_cuda_pte_files_with_provenance(
        sources, fallback, args.min_glibc_version
    )
    args.output_pte.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=args.output_pte.parent, prefix=f".{args.output_pte.name}.", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        result.pte.write_to_file(temporary)
    os.replace(temporary_path, args.output_pte)

    if args.output_ptd is not None:
        if not args.input_ptd:
            raise ValueError("--output-ptd requires --input-ptd")
        args.output_ptd.parent.mkdir(parents=True, exist_ok=True)
        if args.input_ptd[0].resolve() != args.output_ptd.resolve():
            shutil.copyfile(args.input_ptd[0], args.output_ptd)

    print("Merged CUDA code provenance:")
    print("delegate\tkind\ttarget\tsource PTE")
    for entry in result.provenance:
        delegate = f"{entry.delegate[0]}[{entry.delegate[1]}]"
        source = str(entry.source_pte)
        if entry.kind != "cubin":
            source += " [fallback]"
        print(f"{delegate}\t{entry.kind}\t{_target_name(entry)}\t{source}")
    glibc_versions = _glibc_versions_by_target(result.provenance)
    for (target, _), version in glibc_versions.items():
        if version is None:
            print(f"{target} names no known glibc version")
        else:
            print(f"{target} needs glibc {format_glibc_version(version)} or newer")


if __name__ == "__main__":
    main()
