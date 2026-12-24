# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import pytest

# lerobot is not an ExecuTorch dependency.
pytest.importorskip("lerobot", reason="requires lerobot[libero]")

from executorch.examples.qualcomm.robotics.policies.language import fit_language_length
from executorch.examples.qualcomm.robotics.tests.utils import (
    make_preprocessor,
    num_tokens,
)
from lerobot.processor import NewLineTaskProcessorStep, PolicyProcessorPipeline

TASK = "pick up the black bowl"


class TestFitLanguageLength(unittest.TestCase):
    def test_keeps_a_task_of_language_length(self):
        length = num_tokens(f"{TASK}\n")
        self.assertEqual(
            fit_language_length(make_preprocessor(length), {0: TASK}, length), [0]
        )

    def test_drops_a_longer_task(self):
        length = num_tokens(f"{TASK}\n") - 1
        self.assertEqual(
            fit_language_length(make_preprocessor(length), {0: TASK, 1: "go"}, length),
            [1],
        )

    def test_counts_the_newline_of_the_newline_step(self):
        length = num_tokens(TASK)
        self.assertGreater(num_tokens(f"{TASK}\n"), length)
        self.assertEqual(
            fit_language_length(
                make_preprocessor(length, newline=False), {0: TASK}, length
            ),
            [0],
        )
        with self.assertRaises(ValueError):
            fit_language_length(make_preprocessor(length), {0: TASK}, length)

    def test_rejects_a_tokenizer_that_does_not_pad_to_language_length(self):
        length = 16
        for name, preprocessor in (
            ("truncation", make_preprocessor(length, truncation=True)),
            ("padding", make_preprocessor(length, padding="longest")),
            ("max_length", make_preprocessor(length + 1)),
        ):
            with self.subTest(name), self.assertRaises(ValueError):
                fit_language_length(preprocessor, {0: TASK}, length)

    def test_raises_if_every_task_is_dropped(self):
        length = num_tokens(f"{TASK}\n") - 1
        with self.assertRaises(ValueError):
            fit_language_length(make_preprocessor(length), {0: TASK}, length)

    def test_raises_without_a_tokenizer_step(self):
        with self.assertRaises(ValueError):
            fit_language_length(
                PolicyProcessorPipeline(steps=[NewLineTaskProcessorStep()]),
                {0: TASK},
                16,
            )
