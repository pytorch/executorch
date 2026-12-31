# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event


class IsolatedPoolTest(unittest.TestCase):
    def test_shared_pool_is_reused_while_running(self) -> None:
        path = os.environ.get("ET_AUDIO_TEST_ISOLATED_PTE")
        if not path:
            self.skipTest("Set ET_AUDIO_TEST_ISOLATED_PTE and use the CMake extension")
        from executorch.extension.audio.apps.python import TtsModel, TtsStatus

        first = TtsModel(Path(path), threads=2)
        idle = TtsModel(Path(path))
        self.assertGreater(idle.synthesize("Hello.").size, 0)
        with self.assertRaisesRegex(ValueError, r"already uses 2 threads"):
            TtsModel(Path(path), threads=3)

        in_callback, continue_inference = Event(), Event()

        def on_audio(_):
            in_callback.set()
            self.assertTrue(continue_inference.wait(10))
            return False

        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(first.stream, "Hello from Audio Lab.", on_audio)
            try:
                self.assertTrue(in_callback.wait(10))
                second = TtsModel(Path(path), threads=2)
                self.assertEqual(second.sample_rate, first.sample_rate)
                with self.assertRaisesRegex(ValueError, r"already uses 2 threads"):
                    TtsModel(Path(path), threads=4)
            finally:
                continue_inference.set()
            self.assertEqual(result.result(timeout=10), TtsStatus.STOPPED)
        self.assertGreater(second.synthesize("Hello.").size, 0)
