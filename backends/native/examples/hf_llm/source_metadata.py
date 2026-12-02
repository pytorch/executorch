# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve the HF source once and describe only the provenance that is known."""

from __future__ import annotations

import re
from pathlib import Path

from httpx import TransportError
from huggingface_hub import hf_hub_download, ResolvedRevision
from huggingface_hub.utils import HfHubHTTPError, HFValidationError, validate_repo_id
from transformers.utils.hub import extract_commit_hash, hf_api, resolve_revision


def resolve_hf_source(path: str) -> tuple[str | None, dict[str, str]]:
    if Path(path).exists():
        return None, {}
    try:
        validate_repo_id(path)
    except HFValidationError:
        return None, {}
    revision = resolve_revision(path)
    commit = revision.resolved if isinstance(revision, ResolvedRevision) else revision
    if commit is None or not re.fullmatch(r"[0-9a-f]{40}", commit):
        try:
            config_path = hf_hub_download(path, "config.json", revision=revision)
        except (HfHubHTTPError, OSError, TransportError):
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
