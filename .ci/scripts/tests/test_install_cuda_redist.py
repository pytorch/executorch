# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "install_cuda_redist", ROOT / ".ci/scripts/wheel/install_cuda_redist.py"
)
REDIST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REDIST)


class Response(io.BytesIO):
    def __init__(self, data, length=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}


class BrokenResponse(Response):
    def read(self, size=-1):
        if self.tell():
            raise ConnectionResetError("connection reset during transfer")
        return super().read(3)


class CudaRedistDownloadTest(unittest.TestCase):
    def test_retry_after_connection_reset_replaces_only_a_complete_file(self):
        for failure in [
            urllib.error.URLError(ConnectionResetError("connection reset")),
            BrokenResponse(b"partial transfer"),
            Response(b"short", length=20),
        ]:
            with self.subTest(
                failure=type(failure)
            ), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "archive.zip"
                destination.write_bytes(b"previous complete file")
                with mock.patch.object(
                    REDIST.urllib.request,
                    "urlopen",
                    side_effect=[failure, Response(b"complete")],
                ) as request, mock.patch.object(REDIST.time, "sleep"):
                    REDIST._fetch("https://example.invalid/archive.zip", destination)
                self.assertEqual(request.call_count, 2)
                self.assertEqual(destination.read_bytes(), b"complete")
                self.assertEqual(list(Path(directory).iterdir()), [destination])

    def test_permanent_http_errors_fail_without_retry_or_partial_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "archive.zip"
            destination.write_bytes(b"previous")
            failure = urllib.error.HTTPError(
                "https://example.invalid/archive.zip", 403, "Forbidden", None, None
            )
            with mock.patch.object(
                REDIST.urllib.request, "urlopen", side_effect=failure
            ) as request, mock.patch.object(REDIST.time, "sleep") as sleep:
                with self.assertRaises(urllib.error.HTTPError):
                    REDIST._fetch("https://example.invalid/archive.zip", destination)
            self.assertEqual(request.call_count, 1)
            sleep.assert_not_called()
            self.assertEqual(destination.read_bytes(), b"previous")

    def test_retry_limit_preserves_the_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "archive.zip"
            destination.write_bytes(b"previous")
            with mock.patch.object(
                REDIST.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("connection reset"),
            ) as request, mock.patch.object(REDIST.time, "sleep"):
                with self.assertRaises(urllib.error.URLError):
                    REDIST._fetch("https://example.invalid/archive.zip", destination)
            self.assertEqual(request.call_count, 3)
            self.assertEqual(destination.read_bytes(), b"previous")
            self.assertFalse(destination.with_name("archive.zip.part").exists())

    def toolkit_fixture(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("cuda_cudart/lib/cudart.lib", b"fixture library")
        payload = stream.getvalue()
        manifest = {
            "cuda_cudart": {
                "version": "13.2.86",
                "windows-x86_64": {
                    "relative_path": "cuda_cudart.zip",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                },
            }
        }
        return json.dumps(manifest).encode(), payload

    def test_manifest_and_component_downloads_retry_before_toolkit_assembly(self):
        manifest, archive = self.toolkit_fixture()
        failure = urllib.error.URLError("connection reset")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "toolkit"
            args = [
                "install_cuda_redist.py",
                "--train",
                "13.2",
                "--platform",
                "windows-x86_64",
                "--dest",
                str(destination),
                "--components",
                "cuda_cudart",
            ]
            with mock.patch.object(REDIST.sys, "argv", args), mock.patch.object(
                REDIST.urllib.request,
                "urlopen",
                side_effect=[failure, Response(manifest), failure, Response(archive)],
            ) as request, mock.patch.object(REDIST.time, "sleep"):
                REDIST.main()
            self.assertEqual(request.call_count, 4)
            self.assertEqual(
                (destination / "lib/cudart.lib").read_bytes(), b"fixture library"
            )

    def test_checksum_mismatch_still_rejects_toolkit_contents(self):
        manifest, _ = self.toolkit_fixture()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "toolkit"
            args = [
                "install_cuda_redist.py",
                "--train",
                "13.2",
                "--platform",
                "windows-x86_64",
                "--dest",
                str(destination),
                "--components",
                "cuda_cudart",
            ]
            with mock.patch.object(REDIST.sys, "argv", args), mock.patch.object(
                REDIST.urllib.request,
                "urlopen",
                side_effect=[Response(manifest), Response(b"corrupt archive")],
            ):
                with self.assertRaisesRegex(SystemExit, "checksum mismatch"):
                    REDIST.main()
            self.assertEqual(list(destination.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
