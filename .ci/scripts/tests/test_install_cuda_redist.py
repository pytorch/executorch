# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import http.client
import importlib.util
import io
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "install_cuda_redist", ROOT / ".ci/scripts/wheel/install_cuda_redist.py"
)
REDIST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REDIST)
TEST_URL = "https://example.com/cuda.tar.xz"  # @lint-ignore: mocked download URL


class TestCudaRedistributableDownloads(unittest.TestCase):
    def test_retries_transient_connection_and_http_failures(self):
        url = TEST_URL
        for failure in (
            urllib.error.URLError(ConnectionResetError("reset")),
            ConnectionResetError("reset"),
            TimeoutError("timeout"),
            http.client.IncompleteRead(b"partial", 100),
            *(
                urllib.error.HTTPError(url, code, "retry", {}, None)
                for code in (408, 429, 503)
            ),
        ):
            with self.subTest(
                error=failure
            ), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "archive"
                destination.write_bytes(b"partial download")
                with (
                    patch.object(
                        REDIST.urllib.request,
                        "urlopen",
                        side_effect=[failure, io.BytesIO(b"complete")],
                    ) as fetch,
                    patch.object(REDIST.time, "sleep") as sleep,
                ):
                    REDIST._fetch(url, destination)
                self.assertEqual(destination.read_bytes(), b"complete")
                self.assertEqual(fetch.call_count, 2)
                sleep.assert_called_once_with(1)

    def test_does_not_retry_permanent_http_errors(self):
        url = TEST_URL
        for code in (403, 404):
            failure = urllib.error.HTTPError(url, code, "permanent", {}, None)
            with self.subTest(status=code), tempfile.TemporaryDirectory() as directory:
                with (
                    patch.object(
                        REDIST.urllib.request, "urlopen", side_effect=failure
                    ) as fetch,
                    patch.object(REDIST.time, "sleep") as sleep,
                    self.assertRaises(urllib.error.HTTPError) as raised,
                ):
                    REDIST._fetch(url, Path(directory) / "archive")
                self.assertIs(raised.exception, failure)
                self.assertEqual(fetch.call_count, 1)
                sleep.assert_not_called()

    def test_stops_after_four_attempts_with_original_error(self):
        failure = urllib.error.URLError(ConnectionResetError("reset"))
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(
                    REDIST.urllib.request, "urlopen", side_effect=failure
                ) as fetch,
                patch.object(REDIST.time, "sleep") as sleep,
                self.assertRaises(urllib.error.URLError) as raised,
            ):
                REDIST._fetch(TEST_URL, Path(directory) / "archive")
            self.assertIs(raised.exception, failure)
            self.assertEqual(fetch.call_count, 4)
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2, 4])


if __name__ == "__main__":
    unittest.main()
