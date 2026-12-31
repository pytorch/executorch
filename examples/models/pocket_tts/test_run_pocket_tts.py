# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from executorch.examples.models.pocket_tts.run_pocket_tts import prepare_text


class PocketRunnerTest(unittest.TestCase):
    def test_prepare_text(self):
        self.assertEqual(prepare_text(" hello "), ("        Hello.", 5))
        self.assertEqual(
            prepare_text("This is a longer test sentence!"),
            ("This is a longer test sentence!", 3),
        )
        with self.assertRaisesRegex(ValueError, "empty"):
            prepare_text("  ")
