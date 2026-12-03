# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import tempfile
import unittest
from unittest import mock

from executorch.backends.native.examples.hf_llm import source_metadata
from httpx import ProxyError, Request, Response
from huggingface_hub import HfApi, ResolvedRevision


class HFSourceMetadataTest(unittest.TestCase):
    def test_resolved_repository_uses_the_immutable_commit(self) -> None:
        commit = "1" * 40
        revision = ResolvedRevision(commit, initial="main", repo_id="org/model")
        with mock.patch.object(
            source_metadata, "resolve_revision", return_value=revision
        ) as resolve:
            got_revision, metadata = source_metadata.resolve_hf_source("org/model")
        resolve.assert_called_once_with("org/model")
        self.assertIs(got_revision, revision)
        self.assertEqual(
            metadata,
            {
                "general.source.repo_url": "https://huggingface.co/org/model",  # @lint-ignore
                "general.source.revision": commit,
            },
        )
        self.assertNotEqual(metadata["general.source.revision"], str(revision))

    def test_failed_resolution_pins_the_config_snapshot(self) -> None:
        commit = "2" * 40
        for initial in (None, "main", "v1", "abc", ""):
            with (
                self.subTest(initial=initial),
                mock.patch.object(
                    source_metadata, "resolve_revision", return_value=initial
                ),
                mock.patch.object(
                    source_metadata,
                    "hf_hub_download",
                    return_value=f"/cache/models--org--model/snapshots/{commit}/config.json",
                ) as download,
            ):
                revision, metadata = source_metadata.resolve_hf_source("org/model")
            download.assert_called_once_with(
                "org/model", "config.json", revision=initial
            )
            self.assertIsInstance(revision, ResolvedRevision)
            self.assertEqual(revision.resolved, commit)
            self.assertEqual(metadata["general.source.revision"], commit)

    def test_unknown_snapshot_omits_revision_without_refusing_load(self) -> None:
        with (
            mock.patch.object(source_metadata, "resolve_revision", return_value=None),
            mock.patch.object(
                source_metadata, "hf_hub_download", return_value="/unknown/config.json"
            ),
        ):
            revision, metadata = source_metadata.resolve_hf_source("org/model")
        self.assertIsNone(revision)
        self.assertEqual(
            metadata,
            {
                "general.source.repo_url": "https://huggingface.co/org/model",  # @lint-ignore
            },
        )

    def test_provenance_download_failure_does_not_block_normal_loading(self) -> None:
        for error in (
            OSError("offline"),
            source_metadata.HfHubHTTPError(
                "unavailable",
                response=Response(
                    503,
                    request=Request(
                        "GET",
                        "https://huggingface.co/org/model",  # @lint-ignore
                    ),
                ),
            ),
            ProxyError("proxy unavailable"),
        ):
            with (
                self.subTest(error=type(error).__name__),
                mock.patch.object(
                    source_metadata, "resolve_revision", return_value=None
                ),
                mock.patch.object(
                    source_metadata, "hf_hub_download", side_effect=error
                ),
            ):
                revision, metadata = source_metadata.resolve_hf_source("org/model")
            self.assertIsNone(revision)
            self.assertNotIn("general.source.revision", metadata)

    def test_other_hub_endpoints_do_not_claim_public_hf_provenance(self) -> None:
        commit = "3" * 40
        revision = ResolvedRevision(commit, repo_id="org/model")
        for endpoint in (
            "https://hub.example.com",  # @lint-ignore
            "https://hub-ci.huggingface.co",  # @lint-ignore
        ):
            with (
                self.subTest(endpoint=endpoint),
                mock.patch.object(
                    source_metadata, "resolve_revision", return_value=revision
                ),
                mock.patch.object(
                    source_metadata, "hf_api", return_value=HfApi(endpoint=endpoint)
                ),
            ):
                got_revision, metadata = source_metadata.resolve_hf_source("org/model")
            self.assertIs(got_revision, revision)
            self.assertEqual(metadata, {})

    def test_local_directory_does_not_claim_a_hub_identity(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(source_metadata, "resolve_revision") as resolve,
        ):
            revision, metadata = source_metadata.resolve_hf_source(directory)
        self.assertIsNone(revision)
        self.assertEqual(metadata, {})
        resolve.assert_not_called()

    def test_path_like_input_is_not_published_as_an_hf_repository(self) -> None:
        for value in (
            "/missing/path",
            "../config",
            "https://example.com/model",  # @lint-ignore
            "org/model/extra",
        ):
            with (
                self.subTest(value=value),
                mock.patch.object(source_metadata, "resolve_revision") as resolve,
            ):
                self.assertEqual(source_metadata.resolve_hf_source(value), (None, {}))
                resolve.assert_not_called()
