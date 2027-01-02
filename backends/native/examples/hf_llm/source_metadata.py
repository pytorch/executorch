# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve the HF source once and describe only the provenance that is known."""

from __future__ import annotations

import hashlib
import logging
import re
import struct
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from huggingface_hub import (
    hf_hub_download,
    ModelInfo,
    ResolvedRevision,
    try_to_load_from_cache,
)
from huggingface_hub.utils import (
    HfHubHTTPError,
    HFValidationError,
    httpx,  # The Hub's transport: httpx on Hub 1.x, httpx2 on Hub 2.x.
    validate_repo_id,
)
from transformers.utils.hub import extract_commit_hash, hf_api, resolve_revision

logger: logging.Logger = logging.getLogger(__name__)


# The files of a local model directory that its compatibility identity covers,
# where present, in this sorted order: its model definition, processor,
# tokenizer and chat template, not its weights.
CONFIG_IDENTITY_FILES = (
    "chat_template.jinja",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
)


def config_identity(directory: Path) -> dict[str, str]:
    """The compatibility identity of a local model directory with a
    ``config.json``, or nothing without one.

    ``general.source.config.sha256`` is a SHA-256 over each present file of
    ``CONFIG_IDENTITY_FILES``, in order, framed as its name, a NUL, its byte
    length in decimal, a NUL and its bytes; ``general.source.config.files``
    lists the names hashed. Checkpoints that share these files share the
    identity: it says what model, processor and tokenizer a PTN expects, and
    binds no weights.
    """
    names = [name for name in CONFIG_IDENTITY_FILES if (directory / name).is_file()]
    if "config.json" not in names:
        return {}
    digest = hashlib.sha256()
    for name in names:
        data = (directory / name).read_bytes()
        digest.update(f"{name}\0{len(data)}\0".encode())
        digest.update(data)
    return {
        "general.source.config.sha256": digest.hexdigest(),
        "general.source.config.files": ",".join(names),
    }


def resolve_hf_source(path: str) -> tuple[str | None, dict[str, str]]:
    """The revision to load ``path`` at, and its source metadata: the Hub
    repository and revision of a Hub model ID, or the config identity of a
    local model directory."""
    if Path(path).exists():
        return None, config_identity(Path(path)) if Path(path).is_dir() else {}
    try:
        validate_repo_id(path)
    except HFValidationError:
        return None, {}
    revision = resolve_revision(path)
    commit = revision.resolved if isinstance(revision, ResolvedRevision) else revision
    if commit is None or not re.fullmatch(r"[0-9a-f]{40}", commit):
        try:
            config_path = hf_hub_download(path, "config.json", revision=revision)
        except (HfHubHTTPError, OSError, httpx.TransportError):
            config_path = None
        commit = extract_commit_hash(config_path, None)
        if commit is not None:
            revision = ResolvedRevision(commit, repo_id=path)
    if hf_api().endpoint.rstrip("/") != "https://huggingface.co":
        return revision, {}
    metadata = {"general.source.repo_url": f"https://huggingface.co/{path}"}
    if commit is not None:
        metadata["general.source.revision"] = commit
    return revision, metadata


def config_json_digest(path: str, revision: str | None) -> dict[str, str]:
    """``general.source.config_json.sha256``: the SHA-256 of the
    ``config.json`` an export loaded, from a local model directory or, for a
    Hub model ID, the file cached at ``revision`` once the export has loaded
    its config; nothing without one. It makes no Hub request."""
    if Path(path).is_dir():
        config = Path(path) / "config.json"
    elif revision:
        cached = try_to_load_from_cache(path, "config.json", revision=revision)
        config = Path(cached) if isinstance(cached, str) else None
    else:
        config = None
    if config is None or not config.is_file():
        return {}
    return {
        "general.source.config_json.sha256": hashlib.sha256(
            config.read_bytes()
        ).hexdigest()
    }


_MAX_GGUF_KV_BYTES = 64 << 20
_MAX_GGUF_KV_VALUES = 1 << 20
_GGUF_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}


class _GGUFHeader:
    def __init__(self, file: BinaryIO) -> None:
        self.file = file
        file.seek(0, 2)
        self.limit = min(file.tell(), _MAX_GGUF_KV_BYTES)
        file.seek(0)
        self.endian = "<"
        self.values = 0

    def read(self, size: int) -> bytes:
        if size < 0 or self.file.tell() + size > self.limit:
            raise ValueError("GGUF KV probe exceeds its byte bound")
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("Truncated GGUF KV header")
        return data

    def number(self, kind: str) -> int:
        return struct.unpack(self.endian + kind, self.read(struct.calcsize(kind)))[0]

    def skip(self, size: int) -> None:
        if size < 0 or self.file.tell() + size > self.limit:
            raise ValueError("GGUF KV probe exceeds its byte bound")
        self.file.seek(size, 1)

    def skip_value(self, kind: int, count: int = 1, depth: int = 0) -> None:
        if kind not in _GGUF_SCALARS and kind not in (8, 9):
            raise ValueError("Unknown GGUF KV value type")
        self.values += count
        if self.values > _MAX_GGUF_KV_VALUES or depth > 64:
            raise ValueError("GGUF KV probe exceeds its work bound")
        if kind in _GGUF_SCALARS:
            self.skip(struct.calcsize(_GGUF_SCALARS[kind]) * count)
            return
        for _ in range(count):
            if kind == 8:
                self.skip(self.number("Q"))
            elif kind == 9:
                element, length = self.number("I"), self.number("Q")
                self.skip_value(element, length, depth + 1)


def _gguf_split_count(path: str) -> int | None:
    """Probe only the bounded KV header; never parse tensor infos or codecs.

    Unknown or malformed header metadata means provenance is omitted, not an
    export failure. The existing weight loader remains the file validator.
    """
    try:
        with open(path, "rb") as file:
            header = _GGUFHeader(file)
            if header.read(4) != b"GGUF":
                return None
            version = header.read(4)
            if struct.unpack("<I", version)[0] not in (2, 3):
                header.endian = ">"
                if struct.unpack(">I", version)[0] not in (2, 3):
                    return None
            header.number("Q")  # Tensor count; tensor infos are not read.
            kv_count = header.number("Q")
            if kv_count > _MAX_GGUF_KV_VALUES:
                return None
            count, shard, seen = 1, 0, set()
            for _ in range(kv_count):
                length = header.number("Q")
                if length > 65535:
                    return None
                key = header.read(length)
                kind = header.number("I")
                if key in (b"split.count", b"split.no"):
                    if key in seen or kind not in (0, 1, 2, 3, 4, 5, 10, 11):
                        return None
                    seen.add(key)
                    value = header.number(_GGUF_SCALARS[kind])
                    if key == b"split.count":
                        count = value
                    else:
                        shard = value
                else:
                    header.skip_value(kind)
            return count if shard == 0 else None
    except (OSError, ValueError, struct.error):
        return None


def _gguf_hash(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as file:
        while chunk := file.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def gguf_source_metadata(
    path: str, published: ModelInfo | None = None, *, endpoint: str | None = None
) -> dict[str, str]:
    """Hash one local GGUF; never look up its origin on the network.

    A caller may supply HF model_info(files_metadata=True) and its endpoint.
    Origin is recorded only for one published LFS file matching the bytes and
    size at a known commit. Without that evidence, only the hash is recorded.
    Split inputs omit all GGUF provenance until every shard can be recorded.
    """
    if _gguf_split_count(path) != 1:
        logger.warning(
            "GGUF provenance omitted for a split input or unreadable KV header"
        )
        return {}
    sha256, size = _gguf_hash(path)
    prefix = "general.source.gguf."
    metadata = {prefix + "sha256": sha256}
    if published is None or endpoint != "https://huggingface.co":
        return metadata
    try:
        validate_repo_id(published.id)
    except HFValidationError:
        return metadata
    if published.sha is None or not re.fullmatch(r"[0-9a-f]{40}", published.sha):
        return metadata
    matches = [
        file.rfilename
        for file in published.siblings or []
        if file.lfs is not None
        and file.lfs.sha256 == sha256
        and file.lfs.size == size
        and file.size == size
    ]
    if len(matches) == 1:
        filename = PurePosixPath(matches[0])
        if matches[0] and not filename.is_absolute() and ".." not in filename.parts:
            metadata.update(
                {
                    prefix + "repo_url": f"https://huggingface.co/{published.id}",
                    prefix + "revision": published.sha,
                    prefix + "file": matches[0],
                }
            )
    return metadata
