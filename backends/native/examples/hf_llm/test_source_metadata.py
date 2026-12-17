# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import hashlib
import struct
import sys
import tempfile
import unittest
from importlib.util import module_from_spec
from pathlib import Path
from types import ModuleType
from unittest import mock

import huggingface_hub.utils as hub_utils

from executorch.backends.native.examples.hf_llm import source_metadata

from gguf import GGUFReader, GGUFWriter
from huggingface_hub import HfApi, ModelInfo, ResolvedRevision
from huggingface_hub.utils import httpx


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
                response=httpx.Response(
                    503,
                    request=httpx.Request(
                        "GET",
                        "https://huggingface.co/org/model",  # @lint-ignore
                    ),
                ),
            ),
            httpx.ProxyError("proxy unavailable"),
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

    def test_transport_fallback_uses_the_hub_transport(self) -> None:
        repo = "org/model"
        for error_type in (
            httpx.TransportError,
            httpx.ProxyError,
            httpx.ConnectError,
            httpx.ReadTimeout,
        ):
            with (
                self.subTest(error_type=error_type),
                mock.patch.object(
                    source_metadata, "resolve_revision", return_value=None
                ),
                mock.patch.object(
                    source_metadata,
                    "hf_hub_download",
                    side_effect=error_type("offline"),
                ) as download,
            ):
                revision, metadata = source_metadata.resolve_hf_source(repo)
                self.assertIsNone(revision)
                self.assertEqual(
                    metadata,
                    {"general.source.repo_url": f"https://huggingface.co/{repo}"},
                )
                download.assert_called_once_with(repo, "config.json", revision=None)

    def test_separate_hub_transport_without_httpx(self) -> None:
        class HubTransportError(Exception):
            pass

        transport = ModuleType("hub_transport")
        transport.TransportError = HubTransportError
        # Execute a fresh module without modifying the already imported helper.
        spec = source_metadata.__spec__
        if spec is None or spec.loader is None:
            self.fail("source_metadata must have an import loader")
        subject = module_from_spec(spec)
        with (
            mock.patch.dict(sys.modules, {"httpx": None}),
            mock.patch.object(hub_utils, "httpx", transport),
        ):
            spec.loader.exec_module(subject)
            with (
                mock.patch.object(subject, "resolve_revision", return_value=None),
                mock.patch.object(
                    subject, "hf_hub_download", side_effect=HubTransportError("offline")
                ) as download,
            ):
                revision, metadata = subject.resolve_hf_source("org/model")
        self.assertIsNone(revision)
        self.assertNotIn("general.source.revision", metadata)
        download.assert_called_once_with("org/model", "config.json", revision=None)

    def test_transport_fallback_does_not_hide_unrelated_errors(self) -> None:
        with (
            mock.patch.object(source_metadata, "resolve_revision", return_value=None),
            mock.patch.object(
                source_metadata,
                "hf_hub_download",
                side_effect=RuntimeError("not transport"),
            ),
            self.assertRaisesRegex(RuntimeError, "not transport"),
        ):
            source_metadata.resolve_hf_source("org/model")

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

    def test_local_directory_without_config_json_has_no_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for name in ("tokenizer.json", "tokenizer_config.json"):
                Path(directory, name).write_bytes(b"{}")
            Path(directory, "chat_template.jinja").write_bytes(b"{{ messages }}")
            revision, metadata = source_metadata.resolve_hf_source(directory)
        self.assertIsNone(revision)
        self.assertEqual(metadata, {})

    def test_local_directory_records_its_config_identity(self) -> None:
        files = {
            "config.json": b'{"model_type": "m"}',
            "tokenizer.json": b"{}",
            "chat_template.jinja": b"{{ messages }}",
            "model.safetensors": b"weights are not hashed",
            "README.md": b"neither is this",
        }
        expected = hashlib.sha256(
            b"chat_template.jinja\x0014\x00{{ messages }}"
            b'config.json\x0019\x00{"model_type": "m"}'
            b"tokenizer.json\x002\x00{}"
        ).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            for name, data in files.items():
                Path(directory, name).write_bytes(data)
            with mock.patch.object(source_metadata, "resolve_revision") as resolve:
                revision, metadata = source_metadata.resolve_hf_source(directory)
            Path(directory, "model.safetensors").write_bytes(b"other weights")
            _, same_config = source_metadata.resolve_hf_source(directory)
            Path(directory, "tokenizer.json").write_bytes(b'{"x": 1}')
            _, other_tokenizer = source_metadata.resolve_hf_source(directory)
        self.assertIsNone(revision)
        resolve.assert_not_called()
        self.assertEqual(
            metadata,
            {
                "general.source.config.sha256": expected,
                "general.source.config.files": (
                    "chat_template.jinja,config.json,tokenizer.json"
                ),
            },
        )
        self.assertEqual(same_config, metadata)
        self.assertNotEqual(other_tokenizer["general.source.config.sha256"], expected)

    def test_config_json_digest_reads_the_loaded_config_without_the_hub(
        self,
    ) -> None:
        expected = {
            "general.source.config_json.sha256": hashlib.sha256(
                b'{"model_type": "m"}'
            ).hexdigest()
        }
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory, "config.json")
            config.write_bytes(b'{"model_type": "m"}')
            local = source_metadata.config_json_digest(directory, None)
            with mock.patch.object(
                source_metadata, "try_to_load_from_cache", return_value=str(config)
            ) as cached:
                hub = source_metadata.config_json_digest("org/model", "a" * 40)
            with mock.patch.object(
                source_metadata, "try_to_load_from_cache", return_value=None
            ):
                uncached = source_metadata.config_json_digest("org/model", "a" * 40)
            config.unlink()
            missing = source_metadata.config_json_digest(directory, None)
        cached.assert_called_once_with("org/model", "config.json", revision="a" * 40)
        self.assertEqual(local, expected)
        self.assertEqual(hub, expected)
        self.assertEqual(uncached, {})
        self.assertEqual(missing, {})
        self.assertEqual(source_metadata.config_json_digest("org/model", None), {})

    def test_config_identity_covers_a_fixed_sorted_file_list(self) -> None:
        self.assertEqual(
            source_metadata.CONFIG_IDENTITY_FILES,
            (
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
            ),
        )
        self.assertEqual(
            list(source_metadata.CONFIG_IDENTITY_FILES),
            sorted(source_metadata.CONFIG_IDENTITY_FILES),
        )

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


class GGUFSourceMetadataTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = str(Path(self.directory.name) / "local.gguf")
        self._write_file()

    def _write_file(self, split_count: int | str | None = None) -> None:
        writer = GGUFWriter(self.path, "test")
        if isinstance(split_count, str):
            writer.add_string("split.count", split_count)
        elif split_count is not None:
            writer.add_uint16("split.count", split_count)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    def _published(self, filename: str = "nested/source.gguf") -> ModelInfo:
        data = Path(self.path).read_bytes()
        return ModelInfo(
            id="org/model",
            sha="a" * 40,
            siblings=[
                {
                    "rfilename": filename,
                    "size": len(data),
                    "lfs": {
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "size": len(data),
                        "pointerSize": 128,
                    },
                }
            ],
        )

    def test_offline_records_only_actual_bytes_without_hub_calls(self) -> None:
        with mock.patch.object(source_metadata, "hf_api", side_effect=AssertionError):
            metadata = source_metadata.gguf_source_metadata(self.path)
        self.assertEqual(
            metadata,
            {
                "general.source.gguf.sha256": hashlib.sha256(
                    Path(self.path).read_bytes()
                ).hexdigest()
            },
        )

    def test_verified_published_file_can_have_a_different_local_name(self) -> None:
        metadata = source_metadata.gguf_source_metadata(
            self.path, self._published(), endpoint="https://huggingface.co"
        )
        self.assertEqual(
            metadata,
            {
                "general.source.gguf.sha256": hashlib.sha256(
                    Path(self.path).read_bytes()
                ).hexdigest(),
                "general.source.gguf.repo_url": "https://huggingface.co/org/model",  # @lint-ignore
                "general.source.gguf.revision": "a" * 40,
                "general.source.gguf.file": "nested/source.gguf",
            },
        )

    def test_unverified_or_mismatching_published_claims_are_omitted(self) -> None:
        for case in ("hash", "size", "commit", "missing_lfs", "ambiguous", "filename"):
            info = self._published()
            if case == "hash":
                info.siblings[0].lfs.sha256 = "0" * 64
            elif case == "size":
                info.siblings[0].size += 1
            elif case == "commit":
                info.sha = "main"
            elif case == "missing_lfs":
                info.siblings[0].lfs = None
            elif case == "ambiguous":
                info.siblings.append(info.siblings[0])
            else:
                info.siblings[0].rfilename = "../source.gguf"
            with self.subTest(case=case):
                metadata = source_metadata.gguf_source_metadata(
                    self.path, info, endpoint="https://huggingface.co"
                )
                self.assertEqual(set(metadata), {"general.source.gguf.sha256"})

    def test_unknown_or_other_endpoint_does_not_claim_public_hf(self) -> None:
        for endpoint in (
            None,
            "https://hub.example.com",  # @lint-ignore
        ):
            with self.subTest(endpoint=endpoint):
                metadata = source_metadata.gguf_source_metadata(
                    self.path, self._published(), endpoint=endpoint
                )
                self.assertEqual(set(metadata), {"general.source.gguf.sha256"})

    def test_split_input_omits_all_provenance_without_hashing(self) -> None:
        self._write_file(split_count=2)
        with (
            self.assertLogs(source_metadata.logger, level="WARNING") as logs,
            mock.patch.object(
                source_metadata.hashlib, "sha256", side_effect=AssertionError
            ),
        ):
            self.assertEqual(source_metadata.gguf_source_metadata(self.path), {})
        self.assertEqual(len(logs.output), 1)
        self.assertIn("GGUF provenance omitted for a split input", logs.output[0])

    def test_invalid_split_metadata_omits_provenance_without_refusal(self) -> None:
        for count in ("2", 0):
            with self.subTest(count=count):
                self._write_file(split_count=count)
                self.assertEqual(source_metadata.gguf_source_metadata(self.path), {})

    def _raw_gguf(
        self, fields: list[tuple[bytes, int, bytes]], endian: str = "<"
    ) -> None:
        def string(value: bytes) -> bytes:
            return struct.pack(endian + "Q", len(value)) + value

        header = b"GGUF" + struct.pack(endian + "IQQ", 3, 1, len(fields))
        for key, kind, payload in fields:
            header += string(key) + struct.pack(endian + "I", kind) + payload
        # A syntactically complete tensor info whose codec the bundled reader
        # does not know. The provenance probe must never inspect it.
        header += string(b"weight") + struct.pack(endian + "IQIQ", 1, 1, 99, 0)
        header += b"\0" * (-len(header) % 32)
        Path(self.path).write_bytes(header + b"data")

    def test_unknown_tensor_codec_is_not_parsed_by_provenance(self) -> None:
        for count in (None, 1):
            with self.subTest(split_count=count):
                fields = (
                    []
                    if count is None
                    else [(b"split.count", 2, struct.pack("<H", count))]
                )
                self._raw_gguf(fields)
                with self.assertRaises(ValueError):
                    GGUFReader(self.path)
                self.assertEqual(
                    source_metadata.gguf_source_metadata(self.path),
                    {
                        "general.source.gguf.sha256": hashlib.sha256(
                            Path(self.path).read_bytes()
                        ).hexdigest()
                    },
                )

    def test_header_probe_skips_string_and_scalar_arrays(self) -> None:
        strings = (
            struct.pack("<IQ", 8, 2)
            + struct.pack("<Q", 3)
            + b"abc"
            + struct.pack("<Q", 2)
            + b"de"
        )
        numbers = struct.pack("<IQII", 4, 2, 7, 8)
        self._raw_gguf(
            [
                (b"tokens", 9, strings),
                (b"indices", 9, numbers),
                (b"description", 8, struct.pack("<Q", 5) + b"words"),
                (b"split.count", 4, struct.pack("<I", 1)),
            ]
        )
        self.assertEqual(source_metadata._gguf_split_count(self.path), 1)
        self.assertIn(
            "general.source.gguf.sha256",
            source_metadata.gguf_source_metadata(self.path),
        )

    def test_big_endian_header_count_is_read_without_tensor_parsing(self) -> None:
        self._raw_gguf([(b"split.count", 2, struct.pack(">H", 2))], endian=">")
        self.assertEqual(source_metadata._gguf_split_count(self.path), 2)
        self.assertEqual(source_metadata.gguf_source_metadata(self.path), {})

    def test_unreadable_or_over_budget_header_omits_without_refusal(self) -> None:
        cases = [
            b"not GGUF",
            b"GGUF" + struct.pack("<IQQ", 99, 0, 0),
            b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, 1 << 63),
        ]
        for data in cases:
            with self.subTest(data=data):
                Path(self.path).write_bytes(data)
                self.assertEqual(source_metadata.gguf_source_metadata(self.path), {})
        self._raw_gguf([(b"split.count", 2, struct.pack("<H", 1))])
        for limit, value in (("_MAX_GGUF_KV_BYTES", 24), ("_MAX_GGUF_KV_VALUES", 0)):
            with (
                self.subTest(limit=limit),
                mock.patch.object(source_metadata, limit, value),
            ):
                self.assertEqual(source_metadata.gguf_source_metadata(self.path), {})

    def test_unknown_kv_type_and_duplicate_split_count_omit(self) -> None:
        self._raw_gguf([(b"extension", 99, b"unknown")])
        self.assertEqual(source_metadata.gguf_source_metadata(self.path), {})
        field = (b"split.count", 2, struct.pack("<H", 1))
        self._raw_gguf([field, field])
        self.assertEqual(source_metadata.gguf_source_metadata(self.path), {})

    def test_nonzero_or_malformed_shard_index_omits_provenance(self) -> None:
        for fields in (
            [(b"split.no", 2, struct.pack("<H", 1))],
            [
                (b"split.count", 2, struct.pack("<H", 1)),
                (b"split.no", 2, struct.pack("<H", 1)),
            ],
            [(b"split.no", 8, struct.pack("<Q", 1) + b"0")],
        ):
            with self.subTest(fields=fields):
                self._raw_gguf(fields)
                self.assertEqual(source_metadata.gguf_source_metadata(self.path), {})

    def test_empty_array_element_type_is_checked(self) -> None:
        self._raw_gguf([(b"extension", 9, struct.pack("<IQ", 99, 0))])
        self.assertEqual(source_metadata.gguf_source_metadata(self.path), {})
        self._raw_gguf([(b"extension", 9, struct.pack("<IQ", 4, 0))])
        self.assertIn(
            "general.source.gguf.sha256",
            source_metadata.gguf_source_metadata(self.path),
        )

    def test_explicit_single_file_is_supported(self) -> None:
        self._write_file(split_count=1)
        self.assertIn(
            "general.source.gguf.sha256",
            source_metadata.gguf_source_metadata(self.path),
        )

    def test_hash_streams_reads_at_the_chunk_bound(self) -> None:
        payload = b"x" * (2 * 1024 * 1024 + 17)
        with open(self.path, "ab") as file:
            file.write(payload)
        original_open = open
        sizes = []
        with original_open(self.path, "rb") as file:

            def read(size):
                sizes.append(size)
                return file.read(size)

            proxy = mock.MagicMock()
            proxy.__enter__.return_value.read.side_effect = read
            with (
                mock.patch.object(
                    source_metadata,
                    "_gguf_split_count",
                    return_value=1,
                ),
                mock.patch("builtins.open", return_value=proxy),
            ):
                metadata = source_metadata.gguf_source_metadata(self.path)
        self.assertEqual(set(sizes), {1024 * 1024})
        self.assertGreater(len(sizes), 2)
        self.assertEqual(
            metadata["general.source.gguf.sha256"],
            hashlib.sha256(Path(self.path).read_bytes()).hexdigest(),
        )
